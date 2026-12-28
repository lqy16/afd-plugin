# SPDX-License-Identifier: Apache-2.0
"""Reconcile host completions with device calls after all ranks finish."""

import csv
import math
import zipfile
from collections import Counter
from statistics import mean, median

from data import (
    BLOCK,
    COUNTS,
    MBT,
    PAIRS,
    SEED_N,
    SEED_T,
    SEQS,
    WARM_BUDGET,
    WIDTH,
    N,
    T,
    check,
    read,
    save,
)


TOTAL_CARDS = 2 * WIDTH


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(xs):
    a = sorted(x for x in xs if x is not None)
    if not a:
        return {}
    return dict(
        n=len(a),
        mean=mean(a),
        p50=median(a),
        p95=a[math.ceil(0.95 * len(a)) - 1],
        max=a[-1],
    )


def sums(rows):
    t = {
        k: sum(v[k] for v in rows)
        for k in ("length", "cached", "miss", "replay", "scheduled")
    }
    return dict(requests=len(rows), hit=t["cached"] / t["length"], **t)


def window(rows, lo, hi):
    check(hi > lo and len({r["dp"] for r in rows}) == WIDTH, "insufficient DP overlap")
    w = sums(rows)
    seconds = (hi - lo) / 1e9
    rates = {k: w[k] / seconds for k in ("length", "miss", "scheduled")}
    return dict(
        **w,
        seconds=seconds,
        start_ns=lo,
        end_ns=hi,
        cluster_tps=rates,
        card_tps={k: v / TOTAL_CARDS for k, v in rates.items()},
        dp_requests=[sum(r["dp"] == i for r in rows) for i in range(WIDTH)],
    )


def reconcile(r):
    dp, meta, keys = r["rank"], r["meta"], r["keys"]
    check(
        len(keys) == len(meta) and set(keys.values()) == set(meta),
        f"rank {dp} id mismatch",
    )
    requests, calls, seen = [], [], set()
    sched = {s["step"]: s for s in r["schedules"]}
    check(
        not any(s["preempted"] for s in sched.values()),
        "preemption, not a single-pass run",
    )
    for c in r["calls"]:
        parts, starts = c["parts"], c["starts"]
        check(
            (not parts) == c["dummy"]
            and set(parts) == set(starts)
            and 0 <= c["scheduled"] <= MBT
            and c["scheduled"] == sum(parts.values())
            and len(parts) <= SEQS
            and c["rows"] >= c["scheduled"],
            f"rank {dp} inconsistent batch {c['call']}",
        )
        check(math.isfinite(c["fw_ms"]) and c["fw_ms"] > 0, "invalid event time")
        group = []
        for k, tok in parts.items():
            check(k in keys and k not in seen, f"unexpected or split admission {k}")
            seen.add(k)
            key = keys[k]
            m = meta[key]
            hit, rewind = r["admitted"][k]
            L = m["length"]
            check(
                0 <= hit < L
                and hit % BLOCK == 0
                and m["cached"] == hit
                and rewind == min(BLOCK, hit)
                and starts[k] == hit - rewind
                and L - hit + rewind == tok
                and c["step"] <= m["finish_step"],
                f"rank={dp} {key} length={L} output_hit={m['cached']} admission={hit} "
                f"replay={rewind} start={starts[k]} issued={tok}",
            )
            group.append(
                dict(
                    dp=dp,
                    call=c["call"],
                    step=c["step"],
                    key=key,
                    **m,
                    miss=L - hit,
                    replay=rewind,
                    scheduled=tok,
                    start=starts[k],
                )
            )
        requests.extend(group)
        s = sched.get(c["step"], {})
        check(s.get("scheduled", 0) == c["scheduled"], "scheduler and runner disagree")
        calls.append(
            dict(
                dp=dp,
                call=c["call"],
                step=c["step"],
                dummy=int(c["dummy"]),
                seqs=len(group),
                prompt=sum(x["length"] for x in group),
                cached=sum(x["cached"] for x in group),
                miss=sum(x["miss"] for x in group),
                replay=sum(x["replay"] for x in group),
                scheduled=c["scheduled"],
                actual_rows=c["rows"],
                padding=0 if c["dummy"] else c["rows"] - c["scheduled"],
                fw_ms=c["fw_ms"],
                gap_real_ms=c["gap_real_ms"],
                gap_call_ms=c["gap_call_ms"],
                running_before=s.get("running_before"),
                waiting_before=s.get("waiting_before"),
                queue_depth=s.get("depth_before"),
                limit_hint=s.get("limit_hint", "no_schedule"),
                enc0=c["encoder"][0],
                enc1=c["encoder"][1],
                dec0=c["tails"][0],
                dec1=c["tails"][1],
                tickets=c["tickets"],
                parent_ids=" ".join(
                    str(meta[keys[rid]]["id"]) for rid in c["req_order"]
                ),
                ids=" ".join(str(x["id"]) for x in group),
            )
        )
    check(
        seen == set(keys)
        and sum(s["scheduled"] for s in sched.values())
        == sum(c["scheduled"] for c in calls),
        f"incomplete forward mapping dp={dp}",
    )
    return requests, calls


def report(folder, ffn):
    dp_rows, req, calls, schedules = [], [], [], []
    first, last, begin, end, drained = [], [], [], [], []
    warm_ids = set()
    for i in range(WIDTH):
        w = read(folder / f"warm{i}.json")
        d = read(folder / f"work{i}.json")
        check(
            d["rank"] == w["rank"] == i
            and len(d["meta"]) == sum(COUNTS[j] for j in PAIRS[i]),
            "rank counts",
        )
        check(
            not d["config"]["chunked"]
            and d["config"]["scheduled_budget"] == MBT
            and w["config"]["chunked"]
            and w["config"]["scheduled_budget"] == WARM_BUDGET,
            "policy",
        )
        warm = {(m["session"], m["id"], m["length"]) for m in w["meta"].values()}
        check(
            len(warm) == len(w["meta"])
            and warm
            == {
                (m["session"], m["id"], m["length"])
                for m in d["meta"].values()
                if m["turn"] == 0
            },
            f"seed set {i}",
        )
        warm_ids.update(warm)
        rr, cc = reconcile(d)
        timings = [x["finished_ns"] for x in rr]
        first.append(min(timings))
        last.append(max(timings))
        begin.append(d["t0"])
        end.append(d["t1"])
        drained.append(d["t2"])
        req.extend(rr)
        calls.extend(cc)
        schedules.extend(dict(dp=i, **s) for s in d["schedules"])
        real = [c for c in cc if not c["dummy"]]
        dp_rows.append(
            dict(
                dp=i,
                **sums(rr),
                real=len(real),
                dummy=len(cc) - len(real),
                real_ms=sum(c["fw_ms"] for c in real),
                dummy_ms=sum(c["fw_ms"] for c in cc if c["dummy"]),
                steps=d["steps"],
                add_s=d["add_s"],
                span_s=(d["t1"] - d["t0"]) / 1e9,
                first_ns=min(timings),
                last_ns=max(timings),
                warm_s=(w["t1"] - w["t0"]) / 1e9,
                peak_kv=max(s["kv_usage"] for s in d["schedules"]),
            )
        )
    check(
        len(warm_ids) == SEED_N and sum(x[2] for x in warm_ids) == SEED_T,
        "warmup counts",
    )
    check(
        len(req) == len({r["id"] for r in req}) == N
        and sum(r["length"] for r in req) == T,
        "invalid full dataset completion",
    )
    real = [c for c in calls if not c["dummy"]]
    lo, hi = max(first), min(last)
    for r in req:
        r["in_steady"] = int(lo < r["finished_ns"] <= hi)
    common = [r for r in req if r["in_steady"]]
    summary = dict(
        mode="VA035 CLOS 4A4F DP4CP1 EP4 seq256",
        ffn=ffn,
        warm_requests=len(warm_ids),
        steady=window(common, lo, hi),
        full=window(req, min(begin), max(end)),
        including_cleanup_s=(max(drained) - min(begin)) / 1e9,
        start_skew_ms=(max(begin) - min(begin)) / 1e6,
        tail_skew_ms=(max(last) - min(last)) / 1e6,
        first=sums([r for r in req if r["turn"] == 0]),
        later=sums([r for r in req if r["turn"] != 0]),
        actual_rows=sum(c["actual_rows"] for c in real),
        mean_budget_use=mean(c["scheduled"] for c in real) / MBT,
        mean_slot_use=mean(c["seqs"] for c in real) / SEQS,
        real_forwards=len(real),
        dummies=len(calls) - len(real),
        limit_hints=Counter(c["limit_hint"] for c in real),
        batch={
            k: stats([x[k] for x in real])
            for k in (
                "seqs",
                "miss",
                "replay",
                "scheduled",
                "actual_rows",
                "fw_ms",
                "gap_real_ms",
            )
        },
        gap_call_ms=stats([c["gap_call_ms"] for c in calls]),
        dp=dp_rows,
    )
    table(folder / "batches.csv", calls)
    table(folder / "requests.csv", req)
    table(folder / "scheduler.csv", schedules)
    table(folder / "dp.csv", dp_rows)
    summary["enc_rows"] = sum(c["enc0"] + c["enc1"] for c in real)
    summary["dec_rows"] = sum(c["dec0"] + c["dec1"] for c in real)
    check(
        summary["enc_rows"] == summary["actual_rows"] == summary["full"]["scheduled"],
        "DBO row mismatch",
    )
    check(
        summary["dec_rows"] == sum(min(BLOCK, x["scheduled"]) for x in req),
        "DBO suffix mismatch",
    )
    check(
        ffn["routes"] == 6 * 20 * (summary["enc_rows"] + summary["dec_rows"]),
        "FFN route mismatch",
    )
    summary["dp_slot_peak"] = max(v["running_after"] for v in schedules)
    save(folder / "summary.json", summary)
    with zipfile.ZipFile(folder / "metrics.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.iterdir()):
            if p.suffix in (".csv", ".json") and not p.name.startswith(
                ("warm", "work", "raw", "F")
            ):
                z.write(p, p.name)
    print(
        "PASS AFD CLOS M1 seq256",
        N,
        "requests",
        summary["real_forwards"],
        "real",
        summary["dummies"],
        "dummy",
    )
    for k in ("steady", "full"):
        s = summary[k]
        print(
            k,
            "seconds",
            round(s["seconds"], 4),
            "hit",
            round(s["hit"], 6),
            "miss",
            s["miss"],
            "replay",
            s["replay"],
            "TPS/card",
            {m: round(v, 2) for m, v in s["card_tps"].items()},
        )
    print("per DP real/dummy", [(x["real"], x["dummy"]) for x in dp_rows])
    print("per real forward", summary["batch"])
    print("RESULT", folder / "metrics.zip")
