# SPDX-License-Identifier: Apache-2.0
"""Optional VA035 native EP8 instrumentation. No image or model file edits."""

from contextlib import ExitStack, contextmanager
from functools import partial, wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from afd_plugin.v1.worker.npu.flash_metrics import CUT, LAYERS


@contextmanager
def timing_runtime():
    """Bind only the native MoE adapter, including its dry run, to one local ABI."""
    import afd_deep_gemm as dg
    from vllm_ascend.ops.fused_moe import deepgemm_mega_moe as adapter

    image = adapter.load_deepgemm()
    scratch = None

    # The A5 worker chooses its device inside LLM construction. Do not create
    # an NPU context before that. Warmup calls also need the timed JIT key.
    def warmup(y, *args, **kwargs):
        nonlocal scratch
        if scratch is None:
            scratch = torch.zeros(dg._C._sync_trace_shape, dtype=torch.int64, device=y.device)
        dg.fp8_fp4_mega_moe(y, *args, **kwargs, sync_trace=scratch)

    runtime = SimpleNamespace(
        _C=dg._C,
        SymmBuffer=dg.SymmBuffer,
        transform_weights_for_mega_moe=dg.transform_weights_for_mega_moe,
        fp8_fp4_mega_moe=warmup,
        bf16_mega_gate=image.bf16_mega_gate,
    )

    # ### PATCH START: select the timed synchronous kernel in DeepGemmExperts only
    # The image caches kernel/weights/buffer on each layer during construction.
    # Keep its gate, mHC, MQA and all other DeepGEMM consumers unchanged.
    def load_deepgemm():
        return runtime

    with patch.object(adapter, "load_deepgemm", load_deepgemm):
        yield
    # ### PATCH END: native MoE adapter
    if scratch is None:
        raise RuntimeError("VA035 did not initialize the timed MegaMoE backend")


class SyncCapture:
    """One reusable device page and a pinned output per executed forward."""

    def __init__(self, run: Path, rank: int, phase: str, steps: int):
        import afd_deep_gemm as dg

        self.run, self.rank, self.phase = run, rank, phase
        self.kernel = dg.fp8_fp4_mega_moe
        self.page = torch.zeros(
            (LAYERS, *dg._C._sync_trace_shape), dtype=torch.int64, device="npu"
        )
        self.frames = self.page.unbind()
        self.stream = torch.npu.current_stream().npu_stream
        self.records = []
        # Reserve the measured forwards and two drain calls before t0.
        # Keep pages separate so an extra drain never moves live copies.
        self.pages = [self.new_page() for _ in range(steps + 2)]
        self.active = None

    def new_page(self):
        return torch.empty(
            self.page.shape, dtype=self.page.dtype, device="cpu", pin_memory=True
        )

    def launch(self, layer, y, *args, **kwargs):
        if self.active is None:
            raise RuntimeError("Timed MoE outside execute_model")
        if self.stream != torch.npu.current_stream().npu_stream:
            raise RuntimeError("Timed native MoE changed stream")
        index = len(self.active)
        if index >= LAYERS or layer != index:
            raise RuntimeError(f"Unexpected timed layer {layer} at offset {index}")
        self.kernel(y, *args, **kwargs, sync_trace=self.frames[index])
        self.active.append(int(y.shape[0]))

    @contextmanager
    def capture(self, runner):
        # Read physical layer IDs from the actual modules. A skipped tail or
        # dummy must never shift all later records by an assumed 40 calls.
        layers = runner.model.language_model.model.layers
        if len(layers) != LAYERS:
            raise RuntimeError("Expected one complete Flash stack")
        execute = runner.execute_model

        @wraps(execute)
        def record(scheduler_output, *args, **kwargs):
            if self.active is not None:
                raise RuntimeError("Overlapping native forwards would alias the trace page")
            dummy = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
            tokens = 0 if dummy else int(scheduler_output.total_num_scheduled_tokens)
            self.active = []
            try:
                result = execute(scheduler_output, *args, **kwargs)
                if tokens and not self.active:
                    raise RuntimeError("Real forward bypassed the timed MegaMoE backend")
                if self.active:
                    self.copy(tokens)
                return result
            finally:
                self.active = None

        with ExitStack() as stack:
            for layer in layers:
                experts = layer.mlp.experts.routed_experts._deepgemm_mega_moe
                stack.enter_context(
                    patch.object(experts, "kernel", partial(self.launch, layer.layer_idx))
                )
            stack.enter_context(patch.object(runner, "execute_model", record))
            yield

    def copy(self, tokens):
        count = len(self.active)
        if (
            count not in (CUT, LAYERS)
            or self.stream != torch.npu.current_stream().npu_stream
        ):
            raise RuntimeError(f"Invalid stream or incomplete timed forward ({count} layers)")
        index = len(self.records)
        if index == len(self.pages):
            self.pages.append(self.new_page())
        self.pages[index][:count].copy_(self.page[:count], non_blocking=True)
        self.records.append(dict(tokens=tokens, rows=self.active))

    def dump(self):
        # Invoked only after the worker's existing end-of-run device drain.
        if not self.records or not any(call["tokens"] for call in self.records):
            raise RuntimeError("No real synchronous MegaMoE calls captured")
        path = self.run / f"sync_{self.rank}.bin"
        pending = path.with_suffix(".tmp")
        with pending.open("wb") as out:
            for index, record in enumerate(self.records):
                self.pages[index][: len(record["rows"])].numpy().tofile(out)
        pending.replace(path)
        return dict(
            phase=self.phase,
            shape=list(self.page.shape[1:]),
            calls=self.records,
            bytes=path.stat().st_size,
            file=path.name,
        )
