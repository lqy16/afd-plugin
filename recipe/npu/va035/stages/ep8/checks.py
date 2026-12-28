# SPDX-License-Identifier: Apache-2.0
"""Run CPU-only unit checks before launching any workers."""

import os
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS

from inputs import ROOT, check, environment, read, sha
from report import reconcile, window
from worker import Recorder, policy, settle


def test():
    class Event:
        def __init__(self, enable_timing):
            self.t = None

        def record(self):
            self.t = time.perf_counter_ns()

        def elapsed_time(self, b):
            return max(0.001, (b.t - self.t) / 1e6)

    class Model:
        def register_forward_pre_hook(self, func, with_kwargs):
            self.pre = func
            return NS(remove=lambda: None)

        def register_forward_hook(self, func):
            self.post = func
            return NS(remove=lambda: None)

    m = Model()

    def execute(so, dummy_run=False):
        m.pre(
            m, (None, NS(shape=[1 if dummy_run else so.total_num_scheduled_tokens])), {}
        )
        m.post(m, (), None)

    spec = NS(
        max_num_batched_tokens=16384,
        enable_chunked_prefill=True,
        max_num_scheduled_tokens=None,
    )
    shared = NS(scheduler_config=spec)
    runner = NS(
        model=NS(language_model=m),
        execute_model=execute,
        vllm_config=shared,
        scheduler_config=spec,
    )

    def schedule():
        for k, l, n in (("i0", 1024, 768), ("i1", 11, 0)):
            s._mark_prefix_replay(NS(request_id=k, num_tokens=l), n, False)
        return NS(
            num_scheduled_tokens={"i0": 384, "i1": 11},
            total_num_scheduled_tokens=395,
            scheduled_new_reqs=[
                NS(req_id="i0", num_computed_tokens=640),
                NS(req_id="i1", num_computed_tokens=0),
            ],
        )

    s = NS(
        schedule=schedule,
        _mark_prefix_replay=lambda r, n, w: min(n, 128),
        get_request_counts=lambda: (0, 0),
        max_num_active_reqs=128,
        max_model_len=131072,
        get_kv_cache_usage=lambda: 0.1,
        scheduler_config=spec,
        has_requests=lambda: False,
    )
    core = NS(
        scheduler=s,
        batch_queue=[(None, NS(total_num_scheduled_tokens=0), None)],
        batch_queue_size=2,
        post_step=lambda model_executed: None,
        deferred_step=None,
        vllm_config=shared,
    )

    def step():
        core.batch_queue.pop()
        return None, False

    core.step_fn = step
    engine = NS(vllm_config=shared, get_num_unfinished_requests=lambda: 0)
    check(len(settle(engine, core)) == 2, "drain")
    check(policy(engine, core, runner, False)["scheduled_budget"] == 4096, "seed")
    check(not policy(engine, core, runner, True)["chunked"], "switch")
    rec = Recorder(core, runner, NS(npu=NS(Event=Event)))
    with ExitStack() as ctx:
        rec.attach(ctx)
        rec.step = 1
        runner.execute_model(s.schedule())
        rec.step = 2
        runner.execute_model(None, dummy_run=True)
        try:
            s._mark_prefix_replay(NS(num_tokens=17000, request_id="bad"), 0, False)
        except RuntimeError as e:
            check("APC admission" in str(e), "wrong guard")
        else:
            raise RuntimeError("budget guard inactive")
    rec.resolve()
    d = dict(
        rank=0,
        meta={
            "r0": dict(length=1024, cached=768, finish_step=2, id=0),
            "r1": dict(length=11, cached=0, finish_step=2, id=1),
        },
        keys={"i0": "r0", "i1": "r1"},
        admitted=rec.hits,
        calls=rec.calls,
        schedules=rec.schedules,
    )
    req, c = reconcile(d)
    check(
        c[0]["miss"] == 267 and c[0]["replay"] == 128 and c[1]["dummy"] == 1,
        "accounting",
    )
    w = window([dict(r, dp=i) for r in req for i in range(8)], 0, 1000000000)
    check(
        w["card_tps"] == dict(length=1035, miss=267, scheduled=395),
        "variable length rates",
    )
    d["meta"]["r0"]["cached"] = 640
    try:
        reconcile(d)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("bad APC accepted")


if __name__ == "__main__":
    test()
    checked = read(ROOT / "runs/checked.json")
    check(
        sha(ROOT / "inputs.py") == checked["loader"]
        and checked["environment"] == environment(),
        "preflight changed",
    )
    check(
        Path(os.environ["ASCEND_HOME_PATH"]).resolve().name == "cann-9.3.0.P253",
        "CANN mismatch",
    )
    print(
        "CHECK scheduler switch, queue drain, dummy, APC, replay, unequal lengths, overbudget, runtime OK"
    )
