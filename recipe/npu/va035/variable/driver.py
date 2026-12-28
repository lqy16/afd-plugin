# SPDX-License-Identifier: Apache-2.0
"""Execute each lane in a new engine; pair by shard, never by arrival."""

import os
import signal
import sys
import threading
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch
from data import ROOT, WIDTH, check, environment, read, save, sha
from results import report

from afd_plugin.v1.worker.npu.flash_metrics import check_dg_drain, physical_budget

RUN = launch.RUN


def progress(stop):
    offsets = {"A": 0, "F": 0}
    while not stop.wait(15):
        for role in offsets:
            p = RUN / f"{role}.log"
            if not p.is_file():
                continue
            with p.open("rb") as f:
                f.seek(offsets[role])
                lines = f.read().decode(errors="replace").splitlines()
                offsets[role] = f.tell()
            if lines:
                print("PROGRESS", role, lines[-1][:250], flush=True)


def account(reports, workers):
    # By the phase barrier all submissions on every A have completed. A given
    # F has one receipt for each ticket. Interleaving may differ between Fs.
    calls = [read(RUN / f"work{a}.json") for a in range(WIDTH)]
    offset = sum(c["first_task"] for c in calls)
    stop = sum(c["last_task"] for c in calls)
    expected = Counter()
    for a, r in enumerate(calls):
        for c in r["calls"]:
            for stage in range(2):
                for i in range(40):
                    size = c["encoder" if i < 20 else "tails"][stage]
                    if size:
                        expected[2 * a + stage, i, size] += 1
    check(stop - offset == sum(expected.values()), "unexpected work boundaries")
    totals = []
    for f in workers:
        batch = [x for x in f["receipts"] if x[0]][offset:stop]
        actual = Counter((lane, layer, size) for _, lane, layer, size, _ in batch)
        check(expected == actual, f"FFN {f['rank']} stage/layer/row mismatch")
        totals.append(sum(x[-1] for x in batch))
    return dict(
        routes=sum(totals),
        per_f=totals,
        merge_limit=1,
        width=1,
        tickets_per_f=stop - offset,
        first_task=offset,
        last_task=stop,
    )


def main(mode):
    native = mode == "native-apc"
    checked = read(ROOT / "runs/checked.json")
    check(
        checked["environment"] == environment()
        and checked["loader"] == sha(Path(__file__).with_name("data.py")),
        "dataset check is stale",
    )
    save(RUN / "checked.json", checked)
    kv = launch.INITIAL
    cal = RUN.parent / "calibration-apc.json"
    reference = RUN.parent / "answers-native.json"
    if mode in ("apc-jit", "apc-bench"):
        kv = read(cal)["kv_bytes"]
    os.environ["AFD_KV_BYTES"] = str(kv)
    print("VAR LAUNCH", mode, "kv", kv, flush=True)
    launch.HERE = Path(__file__).parent.resolve()
    stop = threading.Event()
    thread = threading.Thread(target=progress, args=(stop,), daemon=True)
    thread.start()
    try:
        launch.supervise(mode, native)
    finally:
        stop.set()
        thread.join()
        for role in ("A", "F"):
            path = RUN / f"{role}.log"
            if path.is_file():
                with path.open("rb") as f:
                    f.seek(max(0, path.stat().st_size - 25000))
                    for l in f.read().decode(errors="replace").splitlines():
                        if l.startswith(
                            (
                                "VAR ",
                                "BENCH ",
                                "RuntimeError",
                                "ValueError",
                                "AssertionError",
                                "TypeError",
                                "ImportError",
                                "ModuleNotFoundError",
                            )
                        ):
                            print(l[:650])
    reports = [read(RUN / f"A{i}.json") for i in range(8 if native else WIDTH)]
    if native:
        answers = [a["answers"] for a in reports]
        check(answers[:WIDTH] == answers[WIDTH:], "native target mismatch")
        save(reference, answers[:WIDTH])
        print(
            "PASS native answers and cache hits",
            sum(len(c["actual"]) for a in answers for c in a.values()),
        )
        return
    workers = [read(RUN / f"F{i}.json") for i in range(WIDTH)]
    check_dg_drain(reports, workers)
    check(
        all(f["merge_limit"] == 1 and set(f["claim_sizes"]) == {1} for f in workers),
        "unintended merge",
    )
    mem = [r["memory"] for r in reports]
    print(
        "VAR HEADROOM GiB",
        [
            [round(r["free"] / 2**30, 2) for r in records]
            for records in [mem, [f["memory"] for f in workers]]
        ],
    )
    if mode == "apc-calibrate":
        check(
            read(reference) == [a["answers"] for a in reports],
            "native comparison failed",
        )
        budget = physical_budget(mem, launch.INITIAL, launch.MARGIN)
        save(cal, dict(kv_bytes=budget, memory=mem, run=str(RUN)))
        print("PASS accuracy APC + native_match, KV_BYTES", budget)
    else:
        ffn = account(reports, workers)
        print("VAR FFN", ffn)
        if os.environ.get("AFD_KV97") == "1":
            save(RUN / "ffn.json", ffn)
        else:
            report(RUN, ffn)
    save(
        RUN.parent / (mode + ".json"),
        dict(run=RUN.name, job=os.getenv("RELAY_JOB_ID"), kv=kv),
    )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, launch.stop)
    main(sys.argv[1])
