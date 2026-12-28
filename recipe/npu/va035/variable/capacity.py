# SPDX-License-Identifier: Apache-2.0
"""Allow a fresh full-sized chunk only when the uncached request exceeds MBT."""

import inspect
import textwrap
from contextlib import contextmanager
from types import MethodType
from unittest.mock import patch


@contextmanager
def oversized_only(scheduler):
    # Patch just this scheduler instance for the formal replay. The unmodified
    # VA0.35 scheduler rejects every oversized prompt indefinitely in this mode.
    # Keep its other caps, queue order, KV allocation and replay accounting.
    original = scheduler.schedule.__func__
    code = textwrap.dedent(inspect.getsource(original))
    guard = "and num_new_tokens > request_token_budget"
    if code.count(guard) != 1 or scheduler.scheduler_config.enable_chunked_prefill:
        raise RuntimeError("Unexpected VA0.35 scheduling policy")
    # ### PATCH START: a request bigger than a whole step can start on an empty step
    code = code.replace(
        guard,
        guard + " and (num_new_tokens <= self.max_num_scheduled_tokens"
        " or request_token_budget != self.max_num_scheduled_tokens)",
    )
    # ### PATCH END: use the normal min() and RUNNING continuation path
    ns = {}
    exec(compile(code, "<apc97 admission>", "exec"), original.__globals__, ns)
    with patch.object(scheduler, "schedule", MethodType(ns["schedule"], scheduler)):
        yield
