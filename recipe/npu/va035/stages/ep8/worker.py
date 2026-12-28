# SPDX-License-Identifier: Apache-2.0
"""VA035 EP8 APC replay from 1761afc with optional synchronous kernel timing."""

import os
import sys
import time
import traceback
from contextlib import ExitStack, nullcontext
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from capacity import OversizeAdmission
from inputs import (
    BLOCK,
    CONTEXT,
    MBT,
    MODEL,
    SEQS,
    WARM_BUDGET,
    WIDTH,
    check,
    load,
    read,
    save,
)
from jit_audit import jit_audit
from prefill_cache import reuse_swa_indices

clock = time.monotonic_ns


def options():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    return dict(
        model=str(MODEL),
        hf_overrides={"engram_layer_ids": [], "engram_num_embeddings": []},
        kv_cache_memory_bytes=int(os.environ["KV97_BYTES"]),
        tokenizer=str(MODEL),
        load_format="safetensors",
        tokenizer_mode="deepseek_v41",
        skip_tokenizer_init=False,
        dtype="bfloat16",
        quantization="deepseek_v4_fp8",
        language_model_only=True,
        generation_config="vllm",
        seed=20261216,
        distributed_executor_backend="external_launcher",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=WIDTH,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=True,
        enable_eplb=True,
        expert_placement_strategy="linear",
        eplb_config=dict(
            num_redundant_experts=32,
            window_size=3,
            step_interval=1000000,
            communicator="torch_gloo",
        ),
        max_model_len=CONTEXT,
        max_num_batched_tokens=MBT,
        max_num_seqs=SEQS,
        enable_prefix_caching=True,
        block_size=BLOCK,
        gpu_memory_utilization=0.85,
        enforce_eager=True,
        enable_chunked_prefill=True,
        async_scheduling=True,
        async_scheduling_depth=2,
        swa_bounded_replay=True,
        disable_log_stats=False,
        moe_backend="deep_gemm_mega_moe",
        sparse_indexer_topk_backend="deep_select",
        attention_backend=AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41,
        additional_config=dict(enable_force_eplb=True, force_eplb_peak_to_mean=1.0),
    )


def verify(engine, core, runner, rank):
    import torch
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.utils import use_deepselect_indexer

    cfg = engine.vllm_config
    p, c, k = cfg.parallel_config, cfg.cache_config, cfg.kernel_config
    s = core.scheduler
    active = dict(
        rank=rank,
        dp_rank=p.data_parallel_rank,
        device=torch.npu.current_device(),
        dp=p.data_parallel_size,
        tp=p.tensor_parallel_size,
        pp=p.pipeline_parallel_size,
        pcp=p.prefill_context_parallel_size,
        dcp=p.decode_context_parallel_size,
        ep=p.enable_expert_parallel,
        dbo=p.enable_dbo,
        slots=s.max_num_active_reqs,
        running_slots=s.max_num_running_reqs,
        budget=s.max_num_scheduled_tokens,
        mbt=s.scheduler_config.max_num_batched_tokens,
        mml=cfg.model_config.max_model_len,
        chunked=s.scheduler_config.enable_chunked_prefill,
        apc=c.enable_prefix_caching,
        block=c.block_size,
        bounded=c.swa_bounded_replay,
        window=s.prefix_replay_tokens,
        async_schedule=s.scheduler_config.async_scheduling,
        depth=core.batch_queue_size,
        force=get_ascend_config().enable_force_eplb,
        eplb=p.enable_eplb,
        redundant=p.eplb_config.num_redundant_experts,
        engram=bool(cfg.engram_config and cfg.engram_config.dp_shared_memory),
        kv_requested=c.kv_cache_memory_bytes,
        has_engram=bool(runner.model.language_model.model.has_engram),
        backend=k.moe_backend,
        indexer=k.sparse_indexer_topk_backend,
        deepselect=use_deepselect_indexer(cfg),
        attention=str(cfg.attention_config.backend),
        runner=type(runner).__name__,
        free_bytes=int(torch.npu.mem_get_info()[0]),
        kv_blocks=getattr(c, "num_gpu_blocks", None),
        util=c.gpu_memory_utilization,
    )
    check(
        engine.dp_group is not None
        and active["dp_rank"] == active["device"] == rank
        and active["dp"] == WIDTH
        and all(active[x] == 1 for x in ("tp", "pp", "pcp", "dcp"))
        and not active["dbo"]
        and all(
            active[x]
            for x in (
                "ep",
                "async_schedule",
                "chunked",
                "apc",
                "bounded",
                "force",
                "eplb",
                "deepselect",
            )
        )
        and not active["has_engram"]
        and active["redundant"] == 32
        and active["backend"] == "deep_gemm_mega_moe"
        and active["indexer"] == "deep_select"
        and active["attention"].endswith("FLASHMLA_MEGA_ATTN_DSV41")
        and active["window"] == active["block"] == BLOCK
        and active["depth"] == 2
        and active["mml"] == CONTEXT
        and active["slots"] == active["running_slots"] == SEQS
        and active["mbt"] == active["budget"] == MBT
        and abs(active["util"] - 0.85) < 1e-6,
        f"unexpected native configuration {active}",
    )
    return active


def settle(engine, core):
    # Only retire queued zero-token administrative steps, never advance new work.
    sch = core.scheduler
    trace = []
    for _ in range(core.batch_queue_size + 2):
        run, wait = sch.get_request_counts()
        q = [int(o.total_num_scheduled_tokens) for _, o, _ in (core.batch_queue or ())]
        trace.append(
            dict(running=run, waiting=wait, pending=bool(sch.has_requests()), q=q)
        )
        check(
            not (
                run
                or wait
                or any(q)
                or core.deferred_step is not None
                or engine.get_num_unfinished_requests()
            ),
            f"undrained work {trace}",
        )
        if not q and not sch.has_requests():
            return trace
        result, executed = core.step_fn()
        core.post_step(model_executed=executed)
        check(
            not executed and not any(x.outputs for x in (result or {}).values()),
            "unexpected forward during administrative drain",
        )
    raise RuntimeError(f"queue not settled {trace}")


def policy(engine, core, runner, hot):
    s = core.scheduler
    check(
        s.get_request_counts() == (0, 0)
        and not core.batch_queue
        and not s.has_requests(),
        "cannot switch a live scheduler",
    )
    budget = MBT if hot else WARM_BUDGET
    cfgs = (
        engine.vllm_config.scheduler_config,
        core.vllm_config.scheduler_config,
        s.scheduler_config,
        runner.vllm_config.scheduler_config,
        runner.scheduler_config,
    )
    for c in {id(c): c for c in cfgs}.values():
        check(c.max_num_batched_tokens == MBT, "build budget changed")
        c.enable_chunked_prefill = not hot
        if getattr(c, "max_num_scheduled_tokens", None) is not None:
            c.max_num_scheduled_tokens = budget
    s.max_num_scheduled_tokens = budget
    check(
        all(c.enable_chunked_prefill == (not hot) for c in cfgs)
        and s.max_num_scheduled_tokens == budget
        and s.max_model_len == CONTEXT,
        "live budget switch failed",
    )
    return dict(
        scheduled_budget=s.max_num_scheduled_tokens,
        chunked=s.scheduler_config.enable_chunked_prefill,
        mbt=MBT,
    )


class Recorder:
    def __init__(self, core, runner, torch):
        self.core, self.runner, self.torch = core, runner, torch
        self.s = core.scheduler
        self.active = None
        self.calls, self.schedules = [], []
        self.hits = {}
        self.step = 0
        self.tried = []

    def attach(self, stack):
        mark, schedule, execute = (
            self.s._mark_prefix_replay,
            self.s.schedule,
            self.runner.execute_model,
        )

        admission = OversizeAdmission(self.s, MBT)
        needs = {}

        @wraps(mark)
        def replay(request, num_hit_tokens, window_loaded):
            rewind = mark(request, num_hit_tokens, window_loaded)
            need = request.num_tokens - num_hit_tokens + rewind
            key = request.request_id
            if window_loaded:
                raise RuntimeError(
                    f"APC admission {key} length={request.num_tokens} "
                    f"hit={num_hit_tokens} replay={rewind} need={need} limit={MBT}"
                )
            self.hits[key] = (int(num_hit_tokens), int(rewind))
            needs[key] = (num_hit_tokens, rewind, need)
            admission.consider(need, not self.tried)
            self.tried.append((key, need))
            return rewind

        @wraps(schedule)
        def observe(*args, **kw):
            self.tried = []
            before = self.s.get_request_counts()
            depth = len(self.core.batch_queue or ())
            out = admission.schedule(schedule, needs, *args, **kw)
            running, waiting = self.s.get_request_counts()
            left = MBT - out.total_num_scheduled_tokens
            missed = [
                (k, n) for k, n in self.tried if k not in out.num_scheduled_tokens
            ]
            reason = (
                "full"
                if left == 0
                else "queue_empty"
                if waiting == 0
                else "slots"
                if running >= self.s.max_num_active_reqs
                else "next_exceeds_remaining"
                if missed and missed[-1][1] > left
                else "other"
            )
            self.schedules.append(
                dict(
                    step=self.step,
                    running_before=before[0],
                    waiting_before=before[1],
                    running_after=running,
                    waiting_after=waiting,
                    depth_before=depth,
                    scheduled=int(out.total_num_scheduled_tokens),
                    seqs=len(out.num_scheduled_tokens),
                    slack=int(left),
                    next_need=int(missed[-1][1]) if missed else None,
                    limit_hint=reason,
                    preempted=len(getattr(out, "preempted_req_ids", None) or ()),
                    kv_usage=float(self.s.get_kv_cache_usage()),
                )
            )
            return out

        @wraps(execute)
        def call(scheduler_output, *args, **kwargs):
            so = scheduler_output
            dummy = bool(kwargs.get("dummy_run", args[1] if len(args) > 1 else False))
            prev = self.active
            cur = dict(
                step=self.step,
                dummy=dummy,
                rows=[],
                scheduled=0 if dummy else int(so.total_num_scheduled_tokens),
                parts={} if dummy else dict(so.num_scheduled_tokens),
                starts={}
                if dummy
                else {
                    r.req_id: int(r.num_computed_tokens) for r in so.scheduled_new_reqs
                },
            )
            self.active = cur
            try:
                return execute(so, *args, **kwargs)
            finally:
                self.active = prev
                if cur["rows"]:
                    self.calls.append(cur)

        model = self.runner.model.language_model
        stack.enter_context(patch.object(self.s, "_mark_prefix_replay", replay))
        stack.enter_context(patch.object(self.s, "schedule", observe))
        stack.enter_context(patch.object(self.runner, "execute_model", call))
        stack.callback(
            model.register_forward_pre_hook(self.begin, with_kwargs=True).remove
        )
        stack.callback(model.register_forward_hook(self.end).remove)

    def begin(self, module, args, kwargs):
        cur = self.active
        positions = kwargs["positions"] if "positions" in kwargs else args[1]
        cur["rows"].append(int(positions.shape[-1]))
        cur["start"] = self.torch.npu.Event(enable_timing=True)
        cur["stop"] = self.torch.npu.Event(enable_timing=True)
        cur["start"].record()

    def end(self, module, args, out):
        self.active["stop"].record()

    def resolve(self):
        prev = real = None
        for i, c in enumerate(self.calls, 1):
            a, b = c.pop("start"), c.pop("stop")
            check(len(c["rows"]) == 1, f"forward count {c['rows']}")
            c.update(
                call=i,
                rows=c["rows"][0],
                fw_ms=a.elapsed_time(b),
                gap_call_ms=prev.elapsed_time(a) if prev is not None else None,
                gap_real_ms=real.elapsed_time(a)
                if real is not None and not c["dummy"]
                else None,
            )
            prev = b
            if not c["dummy"]:
                real = b


def phase(engine, core, runner, group, rank, target, rows, hot, sp):
    import torch
    import torch.distributed as dist

    kind = "work" if hot else "warm"
    config = policy(engine, core, runner, hot)
    rec = Recorder(core, runner, torch)
    done = []
    keys = {}
    meta = {}
    begin_add = clock()
    for r in rows:
        key = f"{kind}_{rank}_{r['id']}"
        internal = engine.add_request(key, {"prompt_token_ids": r["ids"]}, sp)
        check(internal not in keys and key not in meta, "nonunique engine id")
        keys[internal] = key
        meta[key] = {k: v for k, v in r.items() if k != "ids"}
    add_s = (clock() - begin_add) / 1e9
    if rank == 0:
        print(
            f"BENCH {kind} queued rank0={len(rows)} config={config} add_s={add_s:.3f}",
            flush=True,
        )
    seen = set()
    with ExitStack() as stack:
        if hot:
            from sync_capture import SyncCapture

            trace = None
            rec.attach(stack)
            if os.environ.get("AFD_DG_SYNC_TIMING") == "1":
                trace = SyncCapture(target, rank, kind, 192)
                stack.enter_context(trace.capture(runner))
            if os.environ.get("AFD_AUDIT_TRITON") == "1":
                stack.enter_context(jit_audit(target / f"jit_audit{rank}.json", rec))
            if os.environ.get("AFD_PROFILE_HOT") == "1":
                from hot_capture import Capture

                prof = Capture("S", rank)
                prof.start()
                stack.callback(prof.finish)
        torch.npu.synchronize()
        dist.barrier(group=group)
        t0 = last = clock()
        while engine.has_unfinished_requests():
            rec.step += 1
            outs = engine.step()
            now = clock()
            if outs:
                last = now
            check(
                now - last < 420 * 10**9,
                f"{kind} stalled {len(done)}/{len(rows)} step={rec.step}",
            )
            for o in outs:
                key = o.request_id
                check(
                    o.finished
                    and key in meta
                    and key not in seen
                    and len(o.outputs) == 1
                    and len(o.outputs[0].token_ids) == 1
                    and len(o.prompt_token_ids) == meta[key]["length"],
                    f"unexpected result rank={rank} id={key}",
                )
                seen.add(key)
                done.append((key, now, o.num_cached_tokens, rec.step))
            if rank == 0 and rec.step % (10 if hot else 100) == 0:
                print(
                    f"BENCH {kind} step={rec.step} rank0_done={len(done)} "
                    f"elapsed={(now - t0) / 1e9:.2f}s",
                    flush=True,
                )
        torch.npu.synchronize()
        t1 = clock()
    check(len(done) == len(rows), f"{kind} finished={len(done)} expected={len(rows)}")
    dist.barrier(group=group)
    drain = settle(engine, core)
    torch.npu.synchronize()
    t2 = clock()
    dist.barrier(group=group)
    for key, ts, hit, step in done:
        meta[key].update(finished_ns=ts, cached=hit, finish_step=step)
    if hot:
        rec.resolve()
        frames = trace.dump() if trace is not None else None
        events = [dict(tokens=c["scheduled"], ms=c["fw_ms"]) for c in rec.calls]
        save(
            target / f"A{rank}.json",
            dict(rank=rank, sync_timing=frames, work=dict(calls=events)),
        )
    result = dict(
        rank=rank,
        phase=kind,
        t0=t0,
        t1=t1,
        t2=t2,
        add_s=add_s,
        steps=rec.step,
        config=config,
        cleanup=drain,
        meta=meta,
        keys=keys,
        admitted=rec.hits,
        calls=rec.calls,
        schedules=rec.schedules,
    )
    save(target / f"{kind}{rank}.json", result)
    print(
        f"BENCH {kind} rank={rank} finished={len(done)} steps={rec.step} "
        f"calls={len(rec.calls)} span={(t1 - t0) / 1e9:.3f}s cleanup={len(drain) - 1}",
        flush=True,
    )
    dist.barrier(group=group)


def main(rank, target):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from vllm import LLM, SamplingParams
    from vllm.distributed.parallel_state import get_dp_group
    from vllm.sampling_params import RequestOutputKind

    part = read(target / "checked.json")["parts"][rank]
    warm, rows, actual = load(rank, part["sha256"])
    check(
        part == actual and torch.npu.device_count() == WIDTH,
        "runtime input/device mismatch",
    )
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        ignore_eos=True,
        detokenize=False,
        skip_special_tokens=False,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    if rank == 0:
        print("BENCH initializing native DP8 EP8", flush=True)
    from sync_capture import timing_runtime

    # ### PATCH START: the existing APC startup fence for both EP8 kernels
    # Both versions have completed the device sync before this sole barrier.
    # Only replace inference.dist during the one-time SymmBuffer setup.
    from vllm.distributed.parallel_state import get_ep_group

    timed = os.environ.get("AFD_DG_SYNC_TIMING") == "1"
    if timed:
        from afd_deep_gemm.mega import inference
    else:
        from deep_gemm.mega import inference

    def ep_fence(group):
        ep = get_ep_group()
        check(
            group is ep.device_group and group.size() == ep.cpu_group.size(),
            "Unexpected EP membership at init",
        )
        return dist.barrier(group=ep.cpu_group)

    with (
        timing_runtime() if timed else nullcontext(),
        patch.object(inference, "dist", SimpleNamespace(barrier=ep_fence)),
    ):
        llm = LLM(**options())
    # ### PATCH END: startup only
    engine = llm.llm_engine
    core = engine.engine_core.engine_core
    runner = core.model_executor.driver_worker.worker.model_runner
    group = get_dp_group().cpu_group
    active = verify(engine, core, runner, rank)
    save(target / f"active{rank}.json", active)
    if rank == 0:
        print("BENCH ACTIVE", active, flush=True)
    check(
        core.scheduler.connector is None and core.scheduler.ec_connector is None,
        "local cache required",
    )
    dist.barrier(group=group)
    with reuse_swa_indices():
        phase(engine, core, runner, group, rank, target, warm, False, sp)
        phase(engine, core, runner, group, rank, target, rows, True, sp)
    engine.engine_core.shutdown()


if __name__ == "__main__":
    rank = int(os.environ["RANK"])
    target = Path(sys.argv[1])
    try:
        main(rank, target)
    except BaseException:
        msg = traceback.format_exc()
        (target / f"error{rank}.txt").write_text(msg)
        print(f"BENCH ERROR rank={rank} {msg[-1300:]}", flush=True)
        raise
