# SPDX-License-Identifier: Apache-2.0
"""Audit the two-slot A5 runs and compute per-route card cost without NPU libraries."""

import argparse
import csv
import json
import math
import statistics as st
import zipfile
from collections import defaultdict
from pathlib import Path

VARIANTS = ("nova", "four")
A = F = 4
SLOTS = 2
TOPK = 6
MAX_WIDTH = A * SLOTS
SIZES = (4096, 32768)
EP8_ORIGIN = "DG_EP8_BS_256_64K.csv"
# Values in card ns per Top6 route from the Dec 23 native EP8 scan.
EP8 = {4096: 101.8831582038348, 32768: 111.27299979144038}
STAGES = ("send", "ffn", "return", "recv")


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as dst:
        w = csv.DictWriter(dst, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def trials(read, refs, variant, cp, t, limit):
    parts = [read(f"{variant}-{cp}-{rank}.json") for rank in range(A + F)]
    grids = []
    for rank, part in enumerate(parts):
        require(
            (part["variant"], part["cp"], part["rank"]) == (variant, cp, rank),
            "manifest",
        )
        require(
            part["weights"]
            == refs[rank % A]["weights"]["shared" if rank < A else "routed"],
            "weights",
        )
        grids.append(part["series"][f"{t}-{limit}"])
    require(len(set(p["workspace"] for p in parts)) == 1, "workspace")
    for g in zip(*grids, strict=True):
        frame = {(q["round"], q["trial"], q["ticks"], q["generation"]) for q in g}
        require(len(frame) == 1, "timing sequence")
        r, i, delay, gen = frame.pop()
        require(delay in (2000000, 6000000), "delay")
        # Both A slots issue one physical ticket per CP member. In fixed CP
        # modes each F returns one logical receipt for the entire CP group.
        logical = MAX_WIDTH // cp
        expect = [logical // limit, logical, A * SLOTS * t * TOPK // F]
        require(all(q["counts"] == expect for q in g[A:]), "FFN claims")
        total = defaultdict(float)
        guards = []
        for rank, sample in enumerate(g):
            names = (
                ["send", "recv"] + (["return0", "return1"] if variant == "four" else [])
                if rank < A
                else ["ffn"]
            )
            for key in names:
                ms, sleep, submit = sample[key]
                require(
                    0 < ms < 1000 and 0 < sleep < 1000 and submit >= 0, "invalid event"
                )
                guards.append(sleep - submit)
                total["return" if key.startswith("return") else key] += ms
        rows = A * SLOTS * t
        card = {key: total[key] * 1e6 / (rows * TOPK) for key in STAGES}
        yield dict(
            variant=variant,
            cp=cp,
            T=t,
            limit=limit,
            round=r,
            trial=i,
            delay_ms=delay / 1e6,
            generation=gen,
            guard_us=min(guards) * 1000,
            ok=int(min(guards) > 0),
            workspace=parts[0]["workspace"],
            claims=expect[0],
            routes_per_F=expect[2],
            routes_per_claim=expect[2] / expect[0],
            **{
                key + "_ms": total[key] / ((A if key != "ffn" else F) * SLOTS)
                for key in STAGES
            },
            **{key + "_ns": card[key] for key in STAGES},
            card_ns=sum(card.values()),
        )


def report(archive, out):
    all_trials = []
    summaries = []
    comparison = []
    out.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, "bad zip")

        def read(name):
            return json.loads(z.read(name))

        refs = [read(f"native-{a}.json") for a in range(A)]
        require(all(set(p["rows"]) == set(map(str, SIZES)) for p in refs), "EP4 oracle")
        for t in SIZES:
            for cp, limit in [(1, 1), (1, 8), (2, 1), (4, 1)]:
                meta = dict(
                    T=t,
                    shape=f"DP{A // cp}CP{cp}",
                    limit=limit if cp == 1 else "static",
                )
                groups = {
                    v: list(trials(read, refs, v, cp, t, limit)) for v in VARIANTS
                }
                require(len(groups["four"]) == len(groups["nova"]) > 0, "length")
                kept = []
                for pair in zip(*groups.values(), strict=True):
                    require(
                        all(
                            pair[0][k] == pair[1][k]
                            for k in (
                                "round",
                                "trial",
                                "delay_ms",
                                "claims",
                                "routes_per_claim",
                            )
                        ),
                        "pair",
                    )
                    keep = all(x["ok"] for x in pair)
                    for x in pair:
                        x["paired"] = int(keep)
                        all_trials.append(x)
                    if keep:
                        kept.append((pair[0]["round"], pair[0]["trial"]))
                require(
                    len(set(kept)) == len(kept) and len(kept) >= 6,
                    "not enough paired measurements",
                )
                for v in VARIANTS:
                    g = [x for x in groups[v] if x["paired"]]
                    require(len(set(x["delay_ms"] for x in g)) == 2, "missing delay")
                    metrics = {
                        k: st.mean(x[k] for x in g)
                        for k in g[0]
                        if k.endswith(("_ms", "_ns")) and k != "delay_ms"
                    }
                    ratios = [
                        st.mean(x["card_ns"] for x in g if x["round"] == r)
                        for r in sorted(set(u["round"] for u in g))
                    ]
                    delays = [
                        st.mean(x["card_ns"] for x in g if x["delay_ms"] == d)
                        for d in (2, 6)
                    ]
                    cost = metrics["card_ns"]
                    require(
                        math.isclose(
                            cost,
                            sum(metrics[k + "_ms"] for k in STAGES) * 1e6 / (TOPK * t),
                        ),
                        "stage costs",
                    )
                    summ = dict(
                        **meta,
                        variant=v,
                        kept=len(g),
                        dropped=len(groups[v]) - len(g),
                        claims_per_F_pair=g[0]["claims"],
                        logical_width=limit,
                        physical_lanes_per_claim=cp * limit,
                        routes_per_F_per_claim=int(g[0]["routes_per_claim"]),
                        **metrics,
                        per_ffn_ms=metrics["ffn_ms"] * SLOTS / g[0]["claims"],
                        ep8_ns=EP8[t],
                        pct_ep8=cost / EP8[t] * 100,
                        round_range_pct=(max(ratios) - min(ratios)) * 100 / cost,
                        delay_range_pct=abs(delays[0] - delays[1]) * 100 / cost,
                        workspace_bytes=g[0]["workspace"],
                    )
                    summaries.append(summ)
                b, f = summaries[-2:]
                cmp = dict(
                    **meta,
                    ep8_ns=EP8[t],
                    nova_ns=b["card_ns"],
                    four_ns=f["card_ns"],
                    nova_pct_ep8=b["pct_ep8"],
                    four_pct_ep8=f["pct_ep8"],
                    change_pct=(f["card_ns"] / b["card_ns"] - 1) * 100,
                    **{k + "_delta_ns": f[k + "_ns"] - b[k + "_ns"] for k in STAGES},
                    exclude_return_ns=f["card_ns"] - f["return_ns"],
                    kept=len(kept),
                )
                comparison.append(cmp)
                print(
                    meta,
                    *(
                        f"{key}={cmp[key]:.3f}"
                        for key in (
                            "nova_ns",
                            "four_ns",
                            "four_pct_ep8",
                            "change_pct",
                            "exclude_return_ns",
                        )
                    ),
                )
    save(out / "trials.csv", all_trials)
    save(out / "stages.csv", summaries)
    save(out / "comparison.csv", comparison)
    print(
        "VERIFIED",
        len(summaries),
        "cases",
        len(all_trials),
        "total pairs",
        sum(x["paired"] for x in all_trials),
        "accepted pairs",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    options = parser.parse_args()
    report(options.archive, options.out)
