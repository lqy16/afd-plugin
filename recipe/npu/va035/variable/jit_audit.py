# SPDX-License-Identifier: Apache-2.0
"""Observe P253 worker processes and actual Triton code generation separately."""

from collections import Counter
from contextlib import contextmanager
from functools import wraps
from time import monotonic_ns
from unittest.mock import patch

from data import save


@contextmanager
def jit_audit(path, recorder):
    # The audit is optional and never installed outside the timed A workers.
    from triton import knobs
    from triton.backends.ascend import block_batching_worker as batching

    old = knobs.compilation.listener
    attempts = []
    misses = []
    hits = Counter()
    original = batching._attempt

    def listener(**event):
        name = event["src"].name
        if event["cache_hit"]:
            hits[name] += 1
        else:
            misses.append([recorder.step, name])
        if old is not None:
            old(**event)

    # P253's isolated candidate compiler may run even when the baseline binary
    # is a cache hit. Record its phase and result without changing the call.
    @wraps(original)
    def observed(action, *args, **kwargs):
        row = [recorder.step, action, monotonic_ns()]
        attempts.append(row)
        result = original(action, *args, **kwargs)
        row.extend([monotonic_ns(), result.status, result.payload.get("reason")])
        return result

    with (
        patch.object(batching, "_attempt", observed),
        patch.object(knobs.compilation, "listener", listener),
    ):
        try:
            yield
        finally:
            save(path, dict(cache_hits=dict(hits), misses=misses, attempts=attempts))
