# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Validate the uninstrumented VA035 extension against synchronous EP4."""

import importlib
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from compare import check
from compare_equal import DP, LOCAL, ROUTE_SEED, SHAPES, SLOTS, TOPK, Case, fill, sync


def exercise(case, limit, lengths, generation):
    dg, buf = case.dg, case.buf
    lanes = DP * SLOTS
    pending = []
    if case.attn:
        ref = json.loads(Path(f"native{case.rank}.json").read_text())
        for slot in range(SLOTS):
            n = lengths[case.rank * SLOTS + slot]
            size = max(n, min(SHAPES))
            target = buf.acquire(slot, n)
            inputs = (
                target
                if n == size
                else tuple(
                    torch.empty((size, *v.shape[1:]), device=v.device, dtype=v.dtype)
                    for v in target
                )
            )
            sha = fill(inputs, case.rank, size, slot)
            check(
                sha == ref["samples"][f"{size}x{SLOTS}"][str(slot)]["input"],
                "input mismatch",
            )
            if n != size:
                for dst, src in zip(target, inputs, strict=True):
                    dst.copy_(src[:n])
            pending.append(dg.async_attn_send(buf, slot, 0))
    else:
        buf.endpoint.set_merge_limit(limit)
    # Only this test waits for all lanes. Real service never waits to fill a claim.
    sync()
    if not case.attn:
        receipts = torch.empty(
            ((lanes + limit - 1) // limit, lanes, 5), device="npu", dtype=torch.int32
        )
        for claim in receipts:
            dg.async_mega_ffn(buf, claim)
    sync()
    if case.attn:
        for ticket in reversed(pending):
            out = dg.async_attn_recv(buf, ticket).cpu()
            size = max(ticket.rows, min(SHAPES))
            expected = torch.load(
                f"ref-{case.rank}-{size}-{ticket.slot}.pt",
                weights_only=True,
                map_location="cpu",
            )[: ticket.rows]
            check(
                torch.equal(out.view(torch.int16), expected.view(torch.int16)),
                f"BF16 mismatch rank={case.rank} {ticket} limit={limit}",
            )
    else:
        actual = []
        for i, block in enumerate(receipts.cpu().tolist()):
            width = min(lanes - i * limit, limit)
            check(
                all(not any(row) for row in block[width:]), "unexpected receipt padding"
            )
            actual.extend(block[:width])
        expected = []
        for lane, n in enumerate(lengths):
            gen = torch.Generator().manual_seed(ROUTE_SEED + lane)
            ids = torch.randperm(LOCAL * DP, generator=gen)[
                torch.arange(n * TOPK) % (LOCAL * DP)
            ]
            routes = int((ids // LOCAL == case.owner).sum())
            expected.append([generation, lane, 0, n, routes])
        check(
            sorted(actual) == expected,
            f"receipt mismatch F{case.owner} {actual} {expected}",
        )
    sync()
    if case.rank == 0:
        print(
            "MERGE_OK",
            limit,
            list(lengths),
            "rows",
            sum(lengths),
            "BF16 bitwise",
            flush=True,
        )


def main():
    mode = sys.argv[1]
    native = mode == "native"
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dg = importlib.import_module("deep_gemm" if native else "afd_deep_gemm")
    root = Path(os.environ["AFD_DG_ROOT"])
    check(
        Path(dg._C.__file__).resolve().is_relative_to(root) != native,
        "unexpected extension",
    )
    if not native:
        check(dg._C._async_merge_capacity == DP * SLOTS, "requires offline build")
    dist.init_process_group(
        "hccl", device_id=torch.device("npu", rank), timeout=timedelta(seconds=180)
    )
    try:
        check(dist.get_world_size() == (DP if native else DP * 2), "invalid world")
        dist.all_reduce(torch.ones(1, device="npu"))
        sync()
        args = SimpleNamespace(run=Path.cwd(), ref=Path.cwd(), mode=mode, cp=1)
        case = Case(args, rank, dg)
        if native:
            for n in SHAPES:
                case.validate(n, SLOTS)
            case.buf.destroy()
        else:
            lanes = DP * SLOTS
            for generation, (limit, lengths) in enumerate(
                (
                    (8, (4096,) * lanes),
                    (4, (128,) * lanes),
                    (3, (0, 1, 33, 65, 87, 127, 128, 4096)),
                    (1, (4096, 128) * DP),
                ),
                1,
            ):
                exercise(case, limit, lengths, generation)
            case.buf.finish()
            if rank == 0:
                print(
                    "PASS MERGED DG vs image EP4, all BF16 values and receipts"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
