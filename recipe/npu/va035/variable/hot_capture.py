# SPDX-License-Identifier: Apache-2.0
"""Bound native CANN capture to the warm-cache replay, outside device kernels."""

import ctypes as ct
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import torch

# acl/acl_prof.h of CANN 9.3.0.P253
ACL_API = 0x0001
AICPU = 0x0008
RUNTIME_API = 0x0100
GE_API_L0 = 0x0200
TASK_TIME_L0 = 0x0800
AICORE_SHAPE = 0x800000000
NO_PMU = 0xFF
PERIOD_S = 0.020
START_TIMEOUT = 180
ROOT = Path(os.environ["AFD_RUN"])


def save(name, data):
    (ROOT / name).write_text(json.dumps(data, separators=(",", ":")))


def clocks():
    t = time.monotonic_ns()
    wall = time.time_ns()
    return [t, wall, time.monotonic_ns()]


class Capture:
    def __init__(self, role, rank):
        self.tag = f"{role}{rank}"
        self.dir = ROOT / "profiles" / self.tag
        self.dir.mkdir(parents=True, exist_ok=False)
        self.info = {"tag": self.tag}
        lib = ct.CDLL("libmsprofiler.so")

        def bind(symbol, *args, ret=ct.c_int):
            fn = getattr(lib, "aclprof" + symbol)
            fn.argtypes = list(args)
            fn.restype = ret
            return fn

        ptr = ct.c_void_p
        self.init = bind("Init", ct.c_char_p, ct.c_size_t)
        self.create = bind(
            "CreateConfig",
            ct.POINTER(ct.c_uint32),
            ct.c_uint32,
            ct.c_int,
            ptr,
            ct.c_uint64,
            ret=ptr,
        )
        self.begin = bind("Start", ptr)
        self.stop = bind("Stop", ptr)
        self.destroy = bind("DestroyConfig", ptr)
        self.finalize = bind("Finalize")
        self.cfg = None

    def must(self, fn, *a):
        rc = fn(*a)
        self.info[fn.__name__] = rc
        if rc != 0:
            save(f"profile-{self.tag}.json", self.info)
            raise RuntimeError(f"{self.tag} {fn.__name__} failed {rc}")

    def start(self):
        device = ct.c_uint32(torch.npu.current_device())
        mask = ACL_API | RUNTIME_API | GE_API_L0 | TASK_TIME_L0 | AICPU | AICORE_SHAPE
        self.info.update(before=clocks(), device=device.value, mask=mask)
        path = os.fsencode(self.dir)
        self.must(self.init, path, len(path))
        self.cfg = self.create(ct.byref(device), 1, NO_PMU, None, mask)
        if not self.cfg:
            raise RuntimeError(f"{self.tag} null profiling config")
        self.must(self.begin, self.cfg)
        self.info["started"] = clocks()
        print("PROF_ON", self.tag, device.value, flush=True)

    def finish(self):
        self.info["stopping"] = clocks()
        self.must(self.stop, self.cfg)
        self.must(self.destroy, self.cfg)
        self.must(self.finalize)
        self.info["after"] = clocks()
        self.info["prof_dirs"] = [p.name for p in self.dir.glob("PROF_*")]
        save(f"profile-{self.tag}.json", self.info)
        print("PROF_OFF", self.tag, self.info["prof_dirs"], flush=True)


def await_file(path):
    deadline = time.monotonic() + START_TIMEOUT
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"no profiler acknowledgment {path}")
        time.sleep(0.02)


@contextmanager
def f_capture(connector, rank):
    # The service polls while A does its seed. Keep file access off that loop.
    prof = Capture("F", rank)
    arm = threading.Event()

    def notify():
        while not (ROOT / "hot.arm").exists():
            time.sleep(0.05)
        arm.set()

    threading.Thread(target=notify, daemon=True).start()
    normal = connector._check_abort

    def check():
        normal()
        if arm.is_set():
            connector._check_abort = normal
            # Complete the finite preposted idle polls before the first timed claim.
            torch.npu.synchronize()
            prof.start()
            (ROOT / f"F{rank}.capturing").touch()

    connector._check_abort = check
    try:
        yield
    finally:
        connector._check_abort = normal
        if prof.cfg:
            prof.finish()


def sample(rec, done, rows):
    # No tensor reads, stream operations, or function wrapping.
    while not done.wait(PERIOD_S):
        if rec.step > 7:
            return
        now = time.monotonic_ns()
        for tid, frame in sys._current_frames().items():
            if tid == threading.get_ident():
                continue
            stack = []
            for _ in range(64):
                if frame is None:
                    break
                code = frame.f_code
                stack.append(
                    (code.co_filename.rsplit("/", 1)[-1], code.co_name, frame.f_lineno)
                )
                frame = frame.f_back
            if any(
                v[1] in ("phase", "forward", "execute_model", "__call__", "_call_impl")
                for v in stack
            ):
                rows.append([now, rec.step, tid, stack[:20]])


@contextmanager
def hot_capture(rank, rec):
    if rank == 0:
        (ROOT / "hot.arm").touch()
    for i in range(4):
        await_file(ROOT / f"F{i}.capturing")
    prof = Capture("A", rank)
    prof.start()
    done = threading.Event()
    rows = []
    if rank == 0:
        worker = threading.Thread(target=sample, args=(rec, done, rows), daemon=True)
        worker.start()
    try:
        yield
    finally:
        done.set()
        prof.finish()
        if rank == 0:
            worker.join()
            save("host_samples.json", rows)
