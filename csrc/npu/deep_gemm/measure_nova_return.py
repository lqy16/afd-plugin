# SPDX-License-Identifier: Apache-2.0
"""Two same-layer slots: native EP4 oracle, Nova and Nova with ShardReturn."""

import argparse
import importlib
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from compare import check, digest
from compare_equal import (
    CLAMP,
    DP,
    HIDDEN,
    LAYER,
    LOCAL,
    SLOTS,
    TOPK,
    fill,
    fingerprint,
    packed,
    sync,
)
from measure_ready import TICKS, HostFence, event
from sweep_bs import ImageSweep

ROWS = (4096, 32768)
LANES = DP * SLOTS
WORDS = 5


def output_hash(y):
    check(bool(torch.isfinite(y).all()) and bool(y.any()), "nonfinite or empty output")
    return digest((y,))


def oracle(dg, rank, run):
    ref = ImageSweep(dg, rank, DP)
    record = {"weights": ref.weights, "rows": {}}
    for n in ROWS:
        ref.y = torch.empty((n, HIDDEN), dtype=torch.bfloat16, device="npu")
        views = tuple(
            t[:n]
            for t in (ref.buf.x, ref.buf.x_sf, ref.buf.topk_idx, ref.buf.topk_weights)
        )
        slots = []
        for slot in range(SLOTS):
            sha = fill(views, rank, n, slot)
            ref.y.fill_(float("nan"))
            stats = torch.zeros(LOCAL, device="npu", dtype=torch.int32)
            sync()
            ref.issue(stats)
            check(
                all(i == n * TOPK // LOCAL for i in stats.cpu().tolist()),
                "native route count",
            )
            slots.append([sha, output_hash(ref.y)])
        record["rows"][n] = slots
        if not rank:
            print("ORACLE", n, flush=True)
    sync()
    ref.buf.destroy()
    (run / f"native-{rank}.json").write_text(json.dumps(record))


class Sweep:
    def __init__(self, dg, args, rank):
        self.dg = dg
        self.rank = rank
        self.cp = args.cp
        self.a = rank < DP
        self.four = args.variant == "four"
        self.host = HostFence()
        self.sleep = importlib.import_module("deep_gemm._C").npu_sleep
        self.buf = dg.AsyncMegaBuffer(
            dist.group.WORLD, attn_ranks_per_dp=self.cp, clamp=CLAMP
        )
        self.ep = self.buf.endpoint
        check(
            dg._C._async_merge_capacity == LANES and dg._C._async_dims[3] == max(ROWS),
            "expected 64K MBT build",
        )
        check(
            self.buf.combine_transport == "urma"
            and self.buf.source_order == "interleaved"
            and not self.buf.ffn_profile,
            "wrong path",
        )
        check(
            callable(getattr(dg, "async_shard_return", None)) == self.four,
            "wrong branch",
        )
        self.ref = json.loads((args.run / f"native-{rank % DP}.json").read_text())
        w = packed(dg, rank % DP, self.a)
        self.sha = fingerprint(w)
        check(
            self.sha == self.ref["weights"]["shared" if self.a else "routed"], "weights"
        )
        self.buf.bind_weights([w])
        if self.four and self.a:
            dg.async_shard_return(self.buf)
        self.generation = 0
        self.marks = [[event() for _ in range(3)] for _ in range(3)]
        self.sleep(0)
        for marks in self.marks:
            for m in marks:
                m.record()
        sync()

    def setup(self, rows, limit):
        self.rows = rows
        self.limit = limit
        self.claims = LANES // self.cp // limit
        self.record_count = LANES if self.cp == 1 else 1
        if self.a:
            self.outputs = []
            for slot in range(SLOTS):
                views = tuple(t[:rows] for t in self.ep.inputs(slot))
                sha = fill(views, self.rank, rows, slot)
                check(sha == self.ref["rows"][str(rows)][slot][0], "input")
                self.outputs.append(
                    torch.empty((rows, HIDDEN), device="npu", dtype=torch.bfloat16)
                )
        else:
            if self.cp == 1:
                self.ep.set_merge_limit(limit)
            self.receipts = torch.empty(
                (self.claims, self.record_count, WORDS), device="npu", dtype=torch.int32
            )
            self.views = list(self.receipts.unbind())
        sync()

    def validate_output(self, outputs):
        for slot, y in enumerate(outputs):
            check(
                output_hash(y) == self.ref["rows"][str(self.rows)][slot][1],
                f"BF16 mismatch A{self.rank} n={self.rows} slot={slot} generation={self.generation}",
            )

    def validate_claims(self):
        data = self.receipts.cpu().tolist()
        seen = []
        for batch in data:
            valid = [v for v in batch if any(v)]
            check(len(valid) == self.limit, f"bad width {data}")
            seen.extend(valid)
        total = self.cp * self.rows
        expected = [
            [self.generation, i, LAYER, total, total * TOPK // DP]
            for i in range(LANES // self.cp)
        ]
        check(sorted(seen) == expected, f"claim mismatch {data} expected {expected}")
        return [len(data), len(seen), sum(r[-1] for r in seen)]

    def integrated(self):
        # Exercise the actual public API with both CCU streams armed.
        # The readiness fence must only cover the producer, never a pending GET.
        self.generation += 1
        if self.a:
            for s in range(SLOTS):
                self.buf.acquire(s, self.rows)
            tickets = [
                self.dg.async_attn_send(self.buf, s, LAYER) for s in range(SLOTS)
            ]
            torch.npu.current_stream().synchronize()
        self.host.wait()
        if self.a:
            out = [self.dg.async_attn_recv(self.buf, t) for t in reversed(tickets)]
            self.validate_output(list(reversed(out)))
        else:
            for receipt in self.views:
                self.dg.async_mega_ffn(self.buf, receipt)
            self.validate_claims()
        self.host.wait()

    def timed(self, ticks, fn, stream_index=0):
        start, begin, end = self.marks[stream_index]
        before = time.monotonic_ns()
        start.record()
        self.sleep(ticks)
        begin.record()
        fn()
        end.record()
        submit = time.monotonic_ns()
        end.synchronize()
        return (
            begin.elapsed_time(end),
            start.elapsed_time(begin),
            (submit - before) / 1e6,
        )

    def post_pair(self):
        for s in range(SLOTS):
            self.ep.send(s, self.tags[s])

    def post_claims(self):
        for receipt in self.views:
            self.buf.serial += 1
            self.ep.ffn(self.buf.serial, receipt, None)

    def receive_pair(self):
        for s in reversed(range(SLOTS)):
            self.ep.recv(s, self.tags[s], self.outputs[s])

    def step(self, ticks):
        self.generation += 1
        record = {"ticks": ticks, "generation": self.generation}
        if self.a:
            self.tags = [
                self.dg._C._async_ticket(self.generation, LAYER, self.rows)
            ] * SLOTS
            record["send"] = self.timed(ticks, self.post_pair)
        self.host.wait()
        if not self.a:
            record["ffn"] = self.timed(ticks, self.post_claims)
            record["counts"] = self.validate_claims()
        self.host.wait()
        if self.four:
            if self.a:
                # Measure intact gate, CCU and ready publication without waiting
                # for F. Serialize only in the benchmark to charge both returns.
                svc = self.buf.return_stream
                for s in range(SLOTS):
                    with torch.npu.stream(svc.streams[s]):
                        record[f"return{s}"] = self.timed(
                            ticks, lambda s=s: svc.post(s, self.tags[s]), s + 1
                        )
                    self.buf.return_issued += 1
            self.host.wait()
        if self.a:
            record["recv"] = self.timed(ticks, self.receive_pair)
            for slot in self.buf.slots:
                slot.generation = self.generation
        self.host.wait()
        return record

    def one(self, n, limit, args):
        self.setup(n, limit)
        self.integrated()
        for _ in range(3):
            self.step(TICKS[1])
        series = []
        for r in range(args.rounds):
            for k in range(args.repeat):
                if k == args.repeat - 1:
                    if self.a:
                        for y in self.outputs:
                            y.fill_(float("nan"))
                        torch.npu.current_stream().synchronize()
                    self.host.wait()
                record = self.step(TICKS[(r + k) % 2])
                series.append(dict(round=r, trial=k, **record))
            if self.a:
                self.validate_output(self.outputs)
                if self.four:
                    x, y, err = self.ep.return_state()
                    check((x, y, err) == (*self.tags, 0), "incomplete returns")
            self.host.wait()
        return series


def main(args):
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    native = args.variant == "oracle"
    dg = importlib.import_module("deep_gemm" if native else "afd_deep_gemm")
    if not native:
        check(
            Path(dg._C.__file__).resolve().parent
            == Path(os.environ["AFD_DG_ROOT"]) / "afd_deep_gemm",
            "extension path",
        )
    dist.init_process_group(
        "hccl", device_id=torch.device("npu", rank), timeout=timedelta(seconds=300)
    )
    try:
        check(dist.get_world_size() == (DP if native else 2 * DP), "world size")
        dist.all_reduce(torch.ones(1, device="npu"))
        sync()
        if native:
            oracle(dg, rank, args.run)
            return
        bench = Sweep(dg, args, rank)
        data = dict(
            rank=rank,
            variant=args.variant,
            cp=args.cp,
            weights=bench.sha,
            series={},
            workspace=dg._C._async_dims[8],
            path=str(dg._C.__file__),
        )
        for n in ROWS:
            for limit in (LANES, 1) if args.cp == 1 else (1,):
                if not rank:
                    print("START_CASE", args.variant, args.cp, n, limit, flush=True)
                data["series"][f"{n}-{limit}"] = bench.one(n, limit, args)
                (args.run / f"{args.variant}-{args.cp}-{rank}.json").write_text(
                    json.dumps(data)
                )
                if not rank:
                    print(
                        "PASS_CASE",
                        args.variant,
                        args.cp,
                        n,
                        limit,
                        "BF16+claims",
                        flush=True,
                    )
        bench.buf.finish()
        if not rank:
            print("DONE", args.variant, args.cp, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("variant", choices=["oracle", "nova", "four"])
    p.add_argument("cp", type=int, choices=(1, 2, 4))
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--repeat", type=int, default=6)
    main(p.parse_args())
