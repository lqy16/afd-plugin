# SPDX-License-Identifier: Apache-2.0
"""Keep the VA0.35 FlashMLA large-group SWA launch on the ordinary JIT cache."""

from contextlib import contextmanager
from functools import wraps
from inspect import signature
from unittest.mock import patch


@contextmanager
def reuse_swa_indices():
    # Defer VA initialization until the worker has loaded the NPU runtime.
    from vllm_ascend.ops.triton import dsv41_flashmla_prefill as prefill

    kernel = prefill._combine_prefill_indices_kernel
    names = tuple(signature(kernel.fn).parameters)
    reqs = names.index("num_reqs")
    long_width = names.index("LONG_WIDTH")
    run_kernel = kernel.run

    # Upstream dsv41_flashmla_prefill.py supplies positional kernel arguments.
    # Wrap only this JIT instance. Copying Triton's dispatch logic would change
    # kernel identity and prevent reuse of the existing F1 binary.
    @wraps(run_kernel)
    def run(*args, grid, warmup, **kwargs):
        # ### PATCH START: avoid P253's repeated candidate selection on large SWA groups
        if (
            len(args) > long_width
            and args[reqs] > prefill._MAX_REQUESTS_FOR_ROW_TILE
            and args[long_width] == 0
        ):
            kwargs.setdefault("block_batching_factor", 1)
        # ### PATCH END: ordinary F1 launch
        return run_kernel(*args, grid=grid, warmup=warmup, **kwargs)

    with patch.object(kernel, "run", run):
        yield
