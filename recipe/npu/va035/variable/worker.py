# SPDX-License-Identifier: Apache-2.0
"""Native reference or an A/F worker for the in-process variable-length replay."""

import os
import sys
import traceback
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Reuse the fixed-length recipe's model options and native F-side service.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from data import BLOCK, CONTEXT, MBT, SEQS, WIDTH, check, paired, save
from measure import phase, policy, settle
from prefill_cache import reuse_swa_indices
from roles import RANK, RUN, memory, standalone
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import get_dp_group
from vllm.inputs.engine import tokens_input
from vllm.sampling_params import RequestOutputKind
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.utils import use_deepselect_indexer
from worker import engine_options, monitor_worker, prompt_4k


def validation(engine, core, runner, tok, sp, native):
    """Use the same prompts on native and remote experts. Never score forced routing."""
    rank = RANK % WIDTH
    _, a, ans_a = prompt_4k(tok, 2 * rank)
    _, b, ans_b = prompt_4k(tok, 2 * rank + 1)
    pad = tok.encode("记录。", add_special_tokens=False)

    def extend(x, n):
        return x[:1] + (pad * (n // len(pad) + 1))[:n] + x[1:]

    odd = extend(b, 17)
    long = extend(a, 8193)
    cases = {}

    def execute(name, items):
        outs = {}
        for i, (x, salt) in enumerate(items):
            engine.add_request(f"{name}_{i}", tokens_input(x, cache_salt=salt), sp)
        while engine.has_unfinished_requests():
            for o in engine.step():
                check(
                    o.finished
                    and len(o.outputs[0].token_ids) == 1
                    and o.request_id not in outs,
                    "probe output",
                )
                outs[o.request_id] = [o.outputs[0].token_ids[0], o.num_cached_tokens]
        torch.npu.synchronize()
        settle(engine, core)
        check(len(outs) == len(items), f"{name} missing probe outputs")
        return [outs[f"{name}_{i}"] for i in range(len(items))]

    policy(engine, core, runner, False, native)
    execute("seed", [(a[:3072], "a"), (odd, "odd"), (long[:10240], "long")])
    policy(engine, core, runner, True, native)
    for name, items in (
        (
            "partial",
            [
                (a, "a", ans_a, 3072),
                (odd, "odd", ans_b, 4096),
                (long, "long", ans_a, 10240),
            ],
        ),
        ("different_salt", [(a, "separate", ans_a, 0)]),
        (
            "cross",
            [
                (long, "long", ans_a, 12288),
                (odd, "odd", ans_b, 4096),
                (a, "a", ans_a, 3968),
            ],
        ),
        ("single", [(a, "a", ans_a, 3968)]),
    ):
        actual = execute(name, [(x, salt) for x, salt, _, _ in items])
        expected = [
            [tok.encode(ans, add_special_tokens=False)[0], hit]
            for _, _, ans, hit in items
        ]
        cases[name] = dict(actual=actual, expected=expected)
        print("VAR CHECK", RANK, name, actual, expected, flush=True)
        save(RUN / f"check{RANK}.json", cases)
        check(
            actual == expected,
            f"answer or APC mismatch rank={RANK} {name}: {actual} != {expected}",
        )
    return cases


def calibrate(engine, core, sp, tok):
    # Two full forwards at capacity, including a many-request replay.
    _, ids, _ = prompt_4k(tok, RANK)
    for name, width in (("large", 2), ("many", 128)):
        new = MBT // width
        inputs = [
            tokens_input((ids * (new // len(ids) + 1))[:new], cache_salt=f"{name}-{i}")
            for i in range(width)
        ]
        for i, x in enumerate(inputs):
            engine.add_request(f"{name}-{i}", x, sp)
        done = []
        while engine.has_unfinished_requests():
            done.extend(o for o in engine.step() if o.finished)
        torch.npu.synchronize()
        settle(engine, core)
        check(
            len(done) == width and all(o.num_cached_tokens == 0 for o in done),
            "cold full DBO calibration",
        )


def attention(mode, workload, abort):
    native = mode == "native-apc"
    opts = engine_options(native, not native, workload)
    # Accuracy reference uses the same static 384 logical experts as AFD.
    if native:
        opts["enable_eplb"] = False
        opts.pop("eplb_config")
    opts.update(
        enable_prefix_caching=True, gpu_memory_utilization=0.85, disable_log_stats=False
    )
    perf = mode in ("apc-jit", "apc-bench")
    if perf:
        warm, work = paired(RANK)
        if os.environ.get("AFD_KV97") == "1":
            opts["hf_overrides"] = {"engram_layer_ids": [], "engram_num_embeddings": []}
    if RANK == 0:
        print("VAR START", mode, opts, flush=True)
    if native:
        # Pin just the device-synchronized SymmBuffer initialization fence
        # (DeepGEMM fd5d22d8) to the same EP ranks on Gloo. Leave every
        # HCCL transport, kernel and other torch.distributed call untouched.
        from deep_gemm.mega import inference
        from vllm.distributed.parallel_state import get_ep_group

        def ep_fence(group):
            ep = get_ep_group()
            check(
                group is ep.device_group and group.size() == ep.cpu_group.size(),
                "unexpected EP group",
            )
            return dist.barrier(group=ep.cpu_group)

        with patch.object(inference, "dist", SimpleNamespace(barrier=ep_fence)):
            llm = LLM(**opts)
    else:
        llm = LLM(**opts)
    engine = llm.llm_engine
    cfg = engine.vllm_config
    core = engine.engine_core.engine_core
    runner = core.model_executor.driver_worker.worker.model_runner
    group = get_dp_group().cpu_group
    s = core.scheduler
    p = cfg.parallel_config
    conn = None if native else runner.connector
    if conn:
        conn.abort = abort
        # Like the CLOS fixed-length recipe, A ranks finish independently.
        engine.dp_group = None
    active = dict(
        rank=RANK,
        dp=p.data_parallel_size,
        dp_rank=p.data_parallel_rank,
        ep=p.enable_expert_parallel,
        pcp=p.prefill_context_parallel_size,
        dbo=p.enable_dbo,
        slots=s.max_num_active_reqs,
        mbt=s.max_num_scheduled_tokens,
        context=s.max_model_len,
        depth=core.batch_queue_size,
        chunked=s.scheduler_config.enable_chunked_prefill,
        async_scheduling=s.scheduler_config.async_scheduling,
        force=get_ascend_config().enable_force_eplb,
        redundant=p.eplb_config.num_redundant_experts,
        engram=bool(runner.model.language_model.model.has_engram),
        shared=bool(cfg.engram_config and cfg.engram_config.dp_shared_memory),
        apc=cfg.cache_config.enable_prefix_caching,
        block=cfg.cache_config.block_size,
        window=s.prefix_replay_tokens,
        bounded=cfg.cache_config.swa_bounded_replay,
        deepselect=use_deepselect_indexer(cfg),
        attention=str(cfg.attention_config.backend),
        backend=cfg.kernel_config.moe_backend,
        kv_blocks=cfg.cache_config.num_gpu_blocks,
        free_gib=round(torch.npu.mem_get_info()[0] / 2**30, 2),
        kv_requested=opts.get("kv_cache_memory_bytes", 0),
    )
    save(RUN / f"active{RANK}.json", active)
    print("VAR ACTIVE", active, flush=True)
    check(
        active["dp"] == (8 if native else 4)
        and active["dp_rank"] == RANK
        and active["pcp"] == 1
        and all(
            active[k]
            for k in (
                "ep",
                "chunked",
                "async_scheduling",
                "apc",
                "bounded",
                "deepselect",
            )
        )
        and (
            not active["engram"]
            if os.environ.get("AFD_KV97") == "1"
            else active["engram"] and active["shared"]
        )
        and active["context"] == CONTEXT
        and active["slots"] == workload.slots
        and active["depth"] == 2
        and active["block"] == active["window"] == BLOCK
        and active["mbt"] == workload.mbt
        and active["dbo"] != native
        and active["force"] != native
        and active["redundant"] == 0
        and not p.enable_eplb
        and active["attention"].endswith("FLASHMLA_MEGA_ATTN_DSV41")
        and active["backend"] == "deep_gemm_mega_moe",
        f"Bad engine config {active}",
    )
    if conn:
        check(
            conn.merge_limit == 1
            and conn.capacity == MBT // 2
            and conn.force_eplb_ids is not None
            and conn.source_order == "interleaved"
            and conn.combine_transport == "urma"
            and p.num_ubatches == 2,
            "connector drift",
        )
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        ignore_eos=True,
        detokenize=False,
        skip_special_tokens=False,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    dist.barrier(group=group)
    result = dict(rank=RANK)
    if perf:
        with reuse_swa_indices():
            phase(engine, core, runner, group, RANK, RUN, warm, False, sp)
            phase(engine, core, runner, group, RANK, RUN, work, True, sp)
    else:
        with patch.object(conn, "force_eplb_ids", None) if conn else nullcontext():
            result["answers"] = validation(
                engine, core, runner, llm.get_tokenizer(), sp, native
            )
        if conn:
            calibrate(engine, core, sp, llm.get_tokenizer())
    dist.barrier(group=group)
    if conn:
        torch.npu.synchronize()
        result.update(
            memory=memory(runner.physical_kv_bytes, runner.cold_peak),
            sent=conn.dispatched,
            received=conn.combined,
        )
        save(RUN / f"A{RANK}.pre_drain.json", result)
        conn.close()
    save(RUN / f"A{RANK}.json", result)
    dist.barrier(group=group)
    engine.engine_core.shutdown()


if __name__ == "__main__":
    role, mode = sys.argv[1:]
    native = mode == "native-apc"
    shape = SimpleNamespace(
        mbt=MBT // 2 if native else MBT,
        slots=SEQS // 2 if native else SEQS,
        context_limit=CONTEXT,
    )
    try:
        with monitor_worker(role, native) as abort:
            if role == "F":
                with torch.inference_mode():
                    standalone(role, False, shape, abort)
            else:
                attention(mode, shape, abort)
    except BaseException:
        path = RUN / f"error_{role}{RANK}.txt"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(traceback.format_exc())
        tmp.replace(path)
        raise
