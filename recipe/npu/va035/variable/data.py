# SPDX-License-Identifier: Apache-2.0
"""CLOS VA0.35 offline benchmark: immutable data, CPU-only preflight."""

import hashlib
import json
import sys
from importlib.metadata import version
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DATA = Path("/mnt/xds/sfs/h01000394/test_128k_1226/datasets")
MODEL = Path("/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1")
WIDTH, BLOCK, CONTEXT, MBT, SEQS, WARM_BUDGET = 4, 128, 131072, 32768, 256, 8192
SEED_N, SEED_T, N, T = 2346, 157702752, 5185, 239314860
PAIRS = ((4, 5), (2, 7), (3, 1), (0, 6))
COUNTS = [663, 628, 650, 661, 677, 615, 654, 637]
MODELV = "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"
TOKV = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
MAPV = "65191b6a83d5545ce46a9e7f0c9a8d2e05020ffaf5432efef15b91305402e996"


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def read(p):
    with p.open("rb") as f:
        return json.load(f)


def save(p, data):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(p)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def environment():
    check(
        sha(MODEL / "config.json") == MODELV and sha(MODEL / "tokenizer.json") == TOKV,
        "DSV41 Flash config or tokenizer changed",
    )
    index = MODEL / "model.safetensors.index.json"
    shards = sorted(set(read(index)["weight_map"].values()))
    weights = {k: (MODEL / k).stat().st_size for k in shards}
    check(len(weights) == 48 and min(weights.values()) > 8, "weight shards")
    source = read(Path("/usr/share/vllm-ascend/build-info.json"))["components"]
    commits = {k: source[k]["commit_sha"] for k in ("vllm", "vllm_ascend")}
    check(
        commits["vllm"].startswith("4cc0dd4c")
        and commits["vllm_ascend"].startswith("9191355f"),
        f"VA image changed {commits}",
    )
    packages = {
        k: version(k)
        for k in ("vllm", "vllm-ascend", "torch", "torch-npu", "deep-gemm-ascend")
    }
    check("fd5d22d" in packages["deep-gemm-ascend"], "unexpected DG")
    check(sha(DATA / "shard_map.json") == MAPV, "rank assignment changed")
    stats = read(DATA / "stats.json")
    check(
        (stats["kept_records"], stats["kept_sessions"], stats["tokens_total"])
        == (N, SEED_N, T),
        "unexpected dataset",
    )
    return dict(
        commits=commits,
        versions=packages,
        model=str(MODEL),
        weights=weights,
        index=sha(index),
        config=MODELV,
        tokenizer=TOKV,
        data=str(DATA),
        stats=sha(DATA / "stats.json"),
        shard_map=MAPV,
        python=sys.version.split()[0],
        hccl=sha(Path("/etc/hccl_rootinfo.json")),
    )


def load(rank, expected=None):
    mapping = read(DATA / "shard_map.json")
    path = DATA / f"shard_offline_ids_{rank}.json"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None:
        check(digest == expected, f"dataset changed rank {rank}")
    sessions = sorted(json.loads(raw), key=lambda s: s["session"])
    del raw
    check(
        [s["session"] for s in sessions] == sorted(mapping["shards"][rank]),
        f"map {rank}",
    )
    rows = []
    for s in sessions:
        check(s["rounds"], "empty session")
        for j, r in enumerate(sorted(s["rounds"], key=lambda x: x["round"])):
            ids = r["ids"]
            check(
                j == r["round"] and 0 < len(ids) == r["tokens"] < CONTEXT,
                f"bad input rank {rank} session {s['session']} turn {j}",
            )
            rows.append(
                dict(
                    shard=rank,
                    session=s["session"],
                    turn=j,
                    id=r["id"],
                    length=len(ids),
                    ids=ids,
                )
            )
    warm = [r for r in rows if r["turn"] == 0]
    info = dict(
        rank=rank,
        sha256=digest,
        requests=len(rows),
        sessions=len(warm),
        logical=sum(r["length"] for r in rows),
        warm=sum(r["length"] for r in warm),
        longest=max(r["length"] for r in rows),
    )
    check(
        len(rows) == COUNTS[rank] and info["logical"] == mapping["shard_tokens"][rank],
        f"shard size {rank}",
    )
    return warm, rows, info


def precheck():
    env = environment()
    print("ENV_OK", env["commits"], env["versions"], "nshards", len(env["weights"]))
    req, sess, parts = set(), set(), []
    cfg = read(MODEL / "config.json")
    vocab = cfg.get("text_config", cfg)["vocab_size"]
    for i in range(len(COUNTS)):
        warm, rows, info = load(i)
        req.update(r["id"] for r in rows)
        sess.update(r["session"] for r in warm)
        for r in rows:
            check(
                0 <= min(r["ids"]) and max(r["ids"]) < vocab, f"invalid token rank {i}"
            )
        parts.append(info)
        print("SHARD_OK", i, info["requests"], info["logical"], info["longest"])
        del warm, rows, r
    check(
        len(req) == sum(x["requests"] for x in parts) == N
        and len(sess) == sum(x["sessions"] for x in parts) == SEED_N
        and sum(x["logical"] for x in parts) == T
        and sum(x["warm"] for x in parts) == SEED_T,
        "input count, uniqueness or token sum",
    )
    (ROOT / "runs").mkdir(exist_ok=True)
    save(
        ROOT / "runs/checked.json",
        dict(environment=env, parts=parts, loader=sha(Path(__file__))),
    )
    print("DATA_OK", SEED_N, SEED_T, N, T, "longest", max(x["longest"] for x in parts))


if __name__ == "__main__":
    precheck()


def paired(rank):
    verified = read(ROOT / "runs/checked.json")
    parts = []
    for i in PAIRS[rank]:
        expected = verified["parts"][i]
        warm, rows, info = load(i, expected["sha256"])
        check(info == expected, "shard metadata changed")
        parts.append((warm, rows))

    def interleave(a, b):
        return [row for pair in zip_longest(a, b) for row in pair if row is not None]

    return tuple(interleave(a, b) for a, b in zip(*parts, strict=True))
