# SPDX-License-Identifier: Apache-2.0
"""Check the timed EP8 kernel against its regular specialization before replay."""

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import afd_deep_gemm as dg
from compare import (
    EXPERTS,
    TOPK,
    HIDDEN,
    INTERMEDIATE,
    SHARED,
    CLAMP,
    inputs,
    make_weights,
)
from sync_report import decode


def run():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", device_id=torch.device("npu", rank))
    try:
        assert dist.get_world_size() == 8
        group = dist.group.WORLD
        buf = dg.SymmBuffer(
            group, EXPERTS, 16384, TOPK, HIDDEN, INTERMEDIATE, num_shared_experts=SHARED
        )
        a, b, c, d = make_weights(dg, rank)
        page = torch.zeros(dg._C._sync_trace_shape, dtype=torch.int64, device="npu")
        stats = torch.zeros(EXPERTS // 8, dtype=torch.int32, device="npu")
        report = []
        for rows in (128, 4096, 16384, 1, 3271):
            _, expected = inputs(buf, rank, rows)
            out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device="npu")
            for on in (False, True, True):
                stats.zero_()
                out.fill_(float("nan"))
                torch.npu.synchronize()
                dist.barrier()
                dg.fp8_fp4_mega_moe(
                    out,
                    a,
                    b,
                    buf,
                    shared_l1_weights=c,
                    shared_l2_weights=d,
                    activation_clamp=CLAMP,
                    cumulative_local_expert_recv_stats=stats,
                    sync_trace=page if on else None,
                )
                y = out.cpu()
                assert torch.isfinite(y).all() and y.any(), (rank, rows)
                assert torch.equal(stats.cpu().long(), expected), (rank, rows)
                if not on:
                    ref = y
                    continue
                v = page.cpu().numpy().tobytes()
                routes, ns, info = decode(v, rank, rows)
                assert routes == int(expected.sum()), (
                    rank,
                    rows,
                    routes,
                    int(expected.sum()),
                )
                assert not report or report[-1]["end_tick"] < info["start_tick"]
                diff = int((ref.view(torch.int16) != y.view(torch.int16)).sum())
                if diff:
                    raise RuntimeError(
                        f"rank {rank} rows {rows} bit differences {diff}, max={float((ref.float() - y.float()).abs().max())}"
                    )
                report.append(
                    dict(rank=rank, rows=rows, diff=diff, routes=routes, ns=ns, **info)
                )
            if not rank:
                print("KERNEL_MATCH", rows, flush=True)
        Path(os.environ["STAGE_RUN"], f"probe{rank}.json").write_text(
            json.dumps(report)
        )
        dist.barrier()
        buf.destroy()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run()
