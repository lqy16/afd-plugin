# Nova URMA with sharded Dispatch and Combine

Based on Nova 74ce8f70, input sharding 4ddcb172 and the CCU return
protocol in d812fd01. Each A keeps the shared-expert input and scatters the
three remote FP8 bands. A ticket belongs to one original rank, DBO slot,
generation and layer. Interleaved routing chooses the member first, then
the original token selects its physical band. F writes BF16 through URMA
to that band's endpoint and slot. A source publishes no new generation
before its previous Recv. The F output ring and CQ fence period stay at
48 and 16 M blocks for the tested capacities.

On this A5 target the URMA input scatter and the CCU return both request
CLOS layer ID 1. The input scatter previously used the second layer in the
eight-rank graph, already CLOS here. The return previously used MESH layer
0. Missing CLOS links fail setup. The `DG_LINK` records identify the
engine, source, destination, layer, hop count and endpoint fingerprints.
The two CCU slots acquire their channels separately.

Each original A waits on its own four F completions using an AICPU task.
CCU pulls the other three bands, up to 240 MiB per peer per launch. A second
AICPU task on the same stream publishes ready. Two slots use separate
streams and registered staging intervals. AttnRecv reduces local and
repatriated results in original TopK order plus shared output. Each gate
has a finite timeout and the service drains at shutdown.

Build from the repository root inside the A5 container.

```bash
export AFD_MAX_MBT=65536 AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_SOURCE_ORDER=interleaved
bash afd_va035_offline.sh build inside
AFD_DG_MERGE_LIMIT=8 bash afd_va035_offline.sh smoke inside
```

The offline framework uses DP4CP1 + EP4. Set AFD_DG_MERGE_LIMIT=1 to
disable merging. Widths 2 and 4 are static CP groups for standalone use.
These builds require URMA. The old BatchGet experiment is not required.

## Single-operator A/B

Compile both this branch and a clean Nova 74ce8f70 reference with
AFD_MAX_MBT=65536, URMA and interleaved order. With the eight cards free,
run `bash measure_nova_return.sh /path/to/reference` here. This uses
an isolated build in each checkout. Native EP4 is a full-output numerical
oracle. Both 32K and 4K slots are checked against it. Explicit prefill
and completion fences keep other roles outside each timing interval.
The normal four-op API is exercised before timing with both return streams
active. During timings ShardReturn starts after FFN and is charged separately
per slot. Standalone tests always disable dynamic merging. Each F claim
consumes one logical request. CP1 uses a limit of one. CP2 and CP4 keep
their fixed groups. Each pair of slots requires eight, four, or two
claims per F, respectively. The report only selects those unmerged records
and checks actual claim counts. Framework merge settings are independent.

Recompute the paired measurements with Python 3.12 on a CPU.

```bash
python3 -B report_nova_return.py /path/to/raw.zip --out results
```

The denominators are all Top6 routes from both slots of all four A
ranks. Each phase is charged for its four participating cards. One pair
is excluded on both paths if any stage was submitted too late. The
reference column uses the historical uninstrumented native EP8 at the
same rows per input card. The full cost charges ShardReturn including
its gate, CCU READ and completion. The separate exclude_return column
is a sensitivity calculation only. It removes the entire return service.
The actual Send always includes its URMA scatter and completion fence.

Framework settings for 4K are unchanged apart from the four-op path,
interleaved order and the default merge limit. For 32K prefill use
INPUT_LEN=32768, AFD_MBT=65536, NATIVE_MBT=32768 and AFD_MAX_MBT=65536.
The shared context limit then becomes 32896 without a source edit.

## Finite CLOS timing branch

Use this instrumented build only for short offline runs. It reserves an
additional 128 MiB per device for up to 65536 generations per A slot and
262144 F submissions including idle steps. It does not wrap. Attach
`AFD_TIMING_DIR` to save rank-local binary data at drain. In this branch
the normal FFN entry records aggregate waits plus ticket timestamps.
Leave the separate `AFD_DG_FFN_PROFILE` output disabled. Device ticks and
AI CPU monotonic timestamps are separate clocks. The AI CPU clock measures
the grant-to-completion envelope, including CCU launch and publication
overhead. Two independent AIV observers sample readiness of the shared
path and the return. The old single-window cursor is not used.
