# SPDX-License-Identifier: Apache-2.0
"""Async AFD timing. Keep both children in one parent event interval."""

import os
from contextlib import ExitStack
from functools import wraps
from time import monotonic_ns as clock
from unittest.mock import patch

import torch
import torch.distributed as dist
from capacity import OversizeAdmission
from data import CONTEXT, MBT, WARM_BUDGET, check, save
from jit_audit import jit_audit
from vllm.inputs.engine import tokens_input

from afd_plugin.v1.worker.npu.flash_metrics import verify_stages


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


def policy(engine, core, runner, hot, native=False):
    s = core.scheduler
    check(
        s.get_request_counts() == (0, 0)
        and not core.batch_queue
        and not s.has_requests(),
        "cannot switch a live scheduler",
    )
    physical = MBT // 2 if native else MBT
    budget = physical if hot else WARM_BUDGET
    cfgs = (
        engine.vllm_config.scheduler_config,
        core.vllm_config.scheduler_config,
        s.scheduler_config,
        runner.vllm_config.scheduler_config,
        runner.scheduler_config,
    )
    for c in {id(c): c for c in cfgs}.values():
        check(c.max_num_batched_tokens == physical, "build budget changed")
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
        mbt=physical,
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
        self.tickets = []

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
            if (need > MBT and os.getenv("AFD_KV97") != "1") or window_loaded:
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
            cur["ticket_start"] = len(self.tickets)
            self.active = cur
            try:
                return execute(so, *args, **kwargs)
            finally:
                self.active = prev
                if cur["rows"]:
                    cur["ticket_end"] = len(self.tickets)
                    self.calls.append(cur)

        ub = self.runner.ubatch_runner
        prepare = ub.prepare

        @wraps(prepare)
        def capture(input_batch, *args, **kwargs):
            if self.active is not None and not input_batch.is_dummy:
                self.active["parent"] = input_batch.num_scheduled_tokens[
                    : input_batch.num_reqs
                ].tolist()
                self.active["req_order"] = list(
                    input_batch.req_ids[: input_batch.num_reqs]
                )
            return prepare(input_batch, *args, **kwargs)

        stack.enter_context(patch.object(ub, "prepare", capture))
        stack.enter_context(patch.object(self.runner.connector, "trace", self.tickets))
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
        cur.setdefault("host_children_begin", []).append(clock())
        positions = kwargs["positions"] if "positions" in kwargs else args[1]
        cur["rows"].append(int(positions.shape[-1]))
        if len(cur["rows"]) > 1:
            return
        cur["start"] = self.torch.npu.Event(enable_timing=True)
        cur["stop"] = self.torch.npu.Event(enable_timing=True)
        cur["start"].record()

    def end(self, module, args, out):
        self.active.setdefault("host_children_end", []).append(clock())
        if len(self.active["rows"]) == 2:
            self.active["stop"].record()

    def resolve(self):
        prev = real = None
        for i, c in enumerate(self.calls, 1):
            a, b = c.pop("start"), c.pop("stop")
            check(
                len(c["rows"]) == 2 and not c["dummy"],
                f"expected two DBO calls {c['rows']}",
            )
            arows = c["rows"]
            layout = verify_stages(
                self.tickets[c["ticket_start"] : c["ticket_end"]],
                list(c["parts"].values()),
                parent_lengths=c["parent"],
            )
            check(layout["rows"] == arows, f"DBO rows {arows} != {layout}")
            c.update(encoder=arows, tails=layout["tails"], tickets=layout["tickets"])
            check(
                [c["parts"][rid] for rid in c["req_order"]] == c["parent"],
                "DBO request order",
            )
            c.update(
                call=i,
                rows=sum(c["rows"]),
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

    kind = "work" if hot else "warm"
    config = policy(engine, core, runner, hot)
    rec = Recorder(core, runner, torch)
    done = []
    keys = {}
    meta = {}
    begin_add = clock()
    for r in rows:
        key = f"{kind}_{rank}_{r['id']}"
        salt = f"orig-shard-{r['shard']}"
        internal = engine.add_request(key, tokens_input(r["ids"], cache_salt=salt), sp)
        check(
            core.scheduler.requests[internal].cache_salt == salt,
            "cache salt not propagated",
        )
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
            rec.attach(stack)
            if os.environ.get("AFD_AUDIT_TRITON") == "1":
                stack.enter_context(jit_audit(target / f"jit_audit{rank}.json", rec))
            if os.environ.get("AFD_PROFILE_HOT") == "1":
                from hot_capture import hot_capture

                stack.enter_context(hot_capture(rank, rec))
        torch.npu.synchronize()
        dist.barrier(group=group)
        first_task = runner.connector.dispatched
        first_slots = [s.generation for s in runner.connector.buffer.slots]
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
        last_task = runner.connector.dispatched
        last_slots = [s.generation for s in runner.connector.buffer.slots]
        if hot and os.environ.get("AFD_PROFILE_HOT") == "1":
            dist.barrier(group=group)
            save(
                target / f"host_calls{rank}.json",
                dict(
                    t0=t0,
                    t1=t1,
                    calls=[
                        [
                            c["step"],
                            c["scheduled"],
                            c["host_children_begin"],
                            c["host_children_end"],
                        ]
                        for c in rec.calls
                    ],
                ),
            )
    check(len(done) == len(rows), f"{kind} finished={len(done)} expected={len(rows)}")
    dist.barrier(group=group)
    drain = settle(engine, core)
    torch.npu.synchronize()
    t2 = clock()
    dist.barrier(group=group)
    for key, ts, hit, step in done:
        meta[key].update(finished_ns=ts, cached=hit, finish_step=step)
    if hot:
        save(
            target / f"raw{rank}.json",
            dict(
                tickets=rec.tickets,
                calls=[
                    {k: v for k, v in c.items() if k not in ("start", "stop")}
                    for c in rec.calls
                ],
            ),
        )
        rec.resolve()
        check(len(rec.tickets) == last_task - first_task, "phase send mismatch")
    result = dict(
        rank=rank,
        phase=kind,
        t0=t0,
        t1=t1,
        t2=t2,
        add_s=add_s,
        steps=rec.step,
        config=config,
        first_task=first_task,
        last_task=last_task,
        first_slots=first_slots,
        last_slots=last_slots,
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
