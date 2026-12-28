# SPDX-License-Identifier: Apache-2.0
"""Decode VA035 EP8 synchronous timing on the host or offline (stdlib only)."""

import argparse
import csv
import json
import struct
from contextlib import ExitStack
from pathlib import Path

# sync_timing.hpp format 1. Each plane is indexed by physical AI Core.
PLANES, CORES, WORDS = 4, 32, 16
ROW = struct.Struct(f"<{WORDS}Q")
FRAME_BYTES = PLANES * CORES * ROW.size
RANKS, CUT, LAYERS, TOPK = 8, 20, 40, 6
HEADER = (TOPK, 416, 1, 1)  # physical experts include the 32 EPLB replicas
STAGES = ("dispatch_send", "wait_count", "megaffn", "wait_output", "combine_recv")
TOTALS = (*STAGES, "total", "exposed_wait", "execution")
NS_PER_US = 1000
NS_PER_MS = 1_000_000
# Only for VF diagnostics. Exposure uses relative VF position within each
# AIV0 launch/completion pair, never a subtraction across clock domains.
VF_TICKS_PER_US = 1650


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def union_ns(intervals):
    end = total = 0
    for lo, hi in sorted(intervals):
        total += max(0, hi - max(lo, end))
        end = max(end, hi)
    return total


def count_stall(cubes, weights, metadata):
    """Keep only observed count misses concurrent with all Cube metadata joins."""
    lo = max(c[2] for c in cubes)
    hi = min(c[3] for c in cubes)
    intervals = []
    for v, vf in zip(weights, metadata, strict=True):
        begin, sent, polls, prefix, joined, end, _, senders, left, right, expert = vf[:11]
        require(begin <= sent <= prefix <= joined <= end and begin < end, "VF clock order")
        require(0 < senders <= CORES and polls <= prefix - sent, "Bad VF counters")
        require(v[0] <= v[15] <= v[11] <= v[2], "AIV0 metadata order")
        if not polls:
            require(left == right == 0, "Unexpected count miss interval")
            continue
        require(sent <= left <= right <= prefix and right - left <= polls, "Count interval")
        require(expert < HEADER[1] // RANKS, "Invalid local expert ID")
        # Bound VF launch and completion with two scalar timestamps from the
        # same AIV. Queueing and publication overhead make this an estimate.
        length = v[11] - v[15]
        start = v[15] + (left - begin) * length // (end - begin)
        stop = v[15] + (right - begin) * length // (end - begin)
        if max(start, lo) < min(stop, hi):
            intervals.append((max(start, lo), min(stop, hi)))
    return union_ns(intervals), max(0, hi - lo)


def output_stall(vectors, tail):
    """Intersect the observed peer stalls of all AIVs still in flight.

    A vector after its final MTE3 drain no longer constrains the intersection.
    Everything outside its longest route stall and sentinel stall is treated
    as potentially productive, including waits on local shared experts.
    """
    end = max(v[1] for v in vectors)
    busy = []
    for v in vectors:
        begin, finish, entry, reduced, _, shared, peer, left, right, sent, ack = v[:11]
        require(begin <= entry <= reduced <= v[12] <= finish, "AIV clock order")
        require(shared + peer <= reduced - entry, "Overlapping terminal poll counts")
        cursor = tail
        for start, stop, local_lo, local_hi, rank in (
            (left, right, entry, reduced, v[13]),
            (sent, ack, reduced, v[12], v[14]),
        ):
            if start == stop == 0:
                continue
            require(local_lo <= start <= stop <= local_hi and rank < RANKS, "Peer interval")
            if start > cursor:
                busy.append((cursor, start))
            cursor = max(cursor, stop)
        if cursor < finish:
            busy.append((cursor, finish))
    return max(0, end - tail) - union_ns(busy)


def decode(data, rank, rows):
    """Return a five-part wall-time estimate and independent diagnostics."""
    words = list(ROW.iter_unpack(data))
    require(len(words) == PLANES * CORES, "Incomplete timing frame")
    cubes, weights = words[:CORES], words[CORES:2 * CORES]
    vectors, vf = words[CORES:3 * CORES], words[3 * CORES:]
    for c in cubes:
        require(c[9:15] == (rows, rank, *HEADER), "Wrong rank, rows, model or timing ABI")
        require(c[0] <= c[2] <= c[3] <= c[7] <= c[8] <= c[1], "AIC clock order")
    lanes = cubes + vectors
    begin, end = min(v[0] for v in lanes), max(v[1] for v in lanes)
    metadata = max(v[11] for v in weights)
    tail = max(metadata, max(v[2] for v in vectors), max(c[7] for c in cubes))
    require(0 < begin <= metadata <= tail <= end, "Bad kernel envelope")
    count, join = count_stall(cubes, weights, vf)
    output = output_stall(vectors, tail)
    stages = (
        metadata - begin - count, count, tail - metadata, output, end - tail - output
    )
    total = end - begin
    require(total > 0 and min(stages) >= 0 and sum(stages) == total, "Time conservation")
    early = rows - sum(v[4] for v in vectors)
    require(0 <= early <= rows, "Bad early-reduction count")
    # All accumulations here are ns or counts. Core diagnostics are separate
    # columns, never charged a second time to any of the five stages.
    costs = dict(zip(STAGES, stages, strict=True))
    costs.update(total=total, exposed_wait=count + output, execution=total - count - output)
    senders = vf[0][7]
    info = dict(
        start_tick=begin, end_tick=end, early_tokens=early,
        meta_join_all_us=join / NS_PER_US,
        meta_join_max_us=max(c[3] - c[2] for c in cubes) / NS_PER_US,
        vf_send_max_us=max(v[1] - v[0] for v in vf[:senders]) / VF_TICKS_PER_US,
        vf_count_max_us=max(v[2] for v in vf) / VF_TICKS_PER_US,
        vf_contributor_max_us=max(v[4] - v[3] for v in vf) / VF_TICKS_PER_US,
        vf_reverse_max_us=max(v[5] - v[4] for v in vf) / VF_TICKS_PER_US,
        cube_input_mean_us=sum(c[4] for c in cubes) / CORES / NS_PER_US,
        cube_linear1_mean_us=sum(c[5] for c in cubes) / CORES / NS_PER_US,
        cube_reuse_mean_us=sum(c[6] for c in cubes) / CORES / NS_PER_US,
        shared_wait_max_us=max(v[5] for v in vectors) / NS_PER_US,
        route_wait_max_us=max(v[6] for v in vectors) / NS_PER_US,
        sentinel_wait_max_us=max(v[10] - v[9] for v in vectors) / NS_PER_US,
        cleanup_tail_us=(end - max(v[12] for v in vectors)) / NS_PER_US,
    )
    return sum(v[6] for v in vf), costs, info


def write_row(file, writer, row):
    if writer is None:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
    writer.writerow(row)
    return writer


def summarize(run, reports):
    """Decode on job completion or from copied sync_*.bin and A*.json files."""
    require(len(reports) == RANKS, "Expected all eight EP ranks")
    stats = {part: dict(layers=0, rows=0, routes=0, **dict.fromkeys(TOTALS, 0))
             for part in ("encoder", "decoder", "all")}
    real = dummy = ignored = active_rounds = 0
    parsed = run / "sync_timing"
    parsed.mkdir(exist_ok=True)
    with ExitStack() as stack:
        traces = []
        phase = reports[0]["sync_timing"]["phase"]
        for rank, report in enumerate(reports):
            trace = report["sync_timing"]
            name = f"sync_{rank}.bin"
            require(report["rank"] == rank and trace["file"] == name, "Unexpected rank file")
            require(trace["shape"] == [PLANES, CORES, WORDS] and trace["phase"] == phase,
                    "Mixed timing formats or phases")
            calls = trace["calls"]
            size = sum(len(c["rows"]) for c in calls) * FRAME_BYTES
            require((run / name).stat().st_size == trace["bytes"] == size, f"Bad size {name}")
            if phase != "accuracy":
                events = report[phase]["calls"]
                require([e["tokens"] for e in events] == [c["tokens"] for c in calls],
                        f"Event and operator batches differ on rank {rank}")
            traces.append((stack.enter_context((run / name).open("rb")), calls))
        csv_file = stack.enter_context((parsed / "sync.csv").open("w", newline=""))
        batch_file = stack.enter_context((parsed / "batches.csv").open("w", newline=""))
        writer = batch_writer = None
        last_end = [0] * RANKS
        batches = zip(*(calls for _, calls in traces), strict=True)
        for batch, calls in enumerate(batches):
            # A dummy rank still executes routed experts for its active peers.
            # Keep the whole EP collective if any rank scheduled real tokens.
            active = any(call["tokens"] for call in calls)
            active_rounds += int(active)
            n = len(calls[0]["rows"])
            require(n in (CUT, LAYERS) and all(len(c["rows"]) == n for c in calls),
                    f"Unaligned EP group in batch {batch}")
            totals = [0] * RANKS
            for layer in range(n):
                part = "encoder" if layer < CUT else "decoder"
                expected = routed = 0
                for rank, (file, _) in enumerate(traces):
                    call = calls[rank]
                    rows = call["rows"][layer]
                    tokens = call["tokens"]
                    try:
                        routes, costs, detail = decode(file.read(FRAME_BYTES), rank, rows)
                        require(detail["start_tick"] > last_end[rank], "Stale or unordered frame")
                    except ValueError as error:
                        raise ValueError(f"rank={rank} batch={batch} layer={layer}: {error}") from error
                    last_end[rank] = detail["end_tick"]
                    totals[rank] += costs["total"]
                    expected += rows * TOPK
                    routed += routes
                    record = dict(
                        rank=rank, batch=batch, layer=layer, stage=part, dummy=int(not tokens),
                        active_ep=int(active),
                        scheduled=tokens, rows=rows, routes=routes,
                    )
                    record.update({k + "_us": v / NS_PER_US for k, v in costs.items()})
                    writer = write_row(csv_file, writer, dict(**record, **detail))
                    if active:
                        for group in (stats[part], stats["all"]):
                            group["layers"] += 1
                            group["rows"] += rows
                            group["routes"] += routes
                            for key in TOTALS:
                                group[key] += costs[key]
                require(0 <= routed <= expected, f"Bad EP routes at {batch}/{layer}")
                ignored += expected - routed
            for rank, call in enumerate(calls):
                tokens = call["tokens"]
                real += int(bool(tokens))
                dummy += int(not tokens)
                event_ms = None if phase == "accuracy" else reports[rank][phase]["calls"][batch]["ms"]
                row = dict(rank=rank, batch=batch, dummy=int(not tokens), active_ep=int(active), scheduled=tokens,
                           calls=n, first_rows=call["rows"][0], last_rows=call["rows"][-1],
                           forward_ms=event_ms, moe_ms=totals[rank] / NS_PER_MS)
                batch_writer = write_row(batch_file, batch_writer, row)
    require(real > 0 and stats["all"]["routes"] > 0, "No real routed work")
    summary = dict(phase=phase, real_rank_forwards=real, dummy_rank_forwards=dummy,
                   active_ep_rounds=active_rounds, unused_topk_slots_including_dummy=ignored)
    for stage, group in stats.items():
        summary[stage] = dict(
            calls=group["layers"], rows=group["rows"], routes=group["routes"],
            mean_ms_per_rank_forward={
                key: round(group[key] / NS_PER_MS / (RANKS * active_rounds), 6)
                for key in TOTALS
            },
            ns_card_per_route={
                key: round(group[key] / group["routes"], 6) if group["routes"] else None
                for key in TOTALS
            },
        )
    (parsed / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    workers = [json.loads((root / f"A{i}.json").read_text()) for i in range(RANKS)]
    print(json.dumps(summarize(root, workers), indent=2))
