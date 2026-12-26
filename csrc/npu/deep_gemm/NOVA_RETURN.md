# Nova URMA with sharded Dispatch and Combine

Based on Nova 74ce8f70, input sharding 4ddcb172 and the CCU return
protocol in d812fd01. Each A keeps the shared-expert input and scatters the
three remote FP8 bands. A ticket belongs to one original rank, DBO slot,
generation and layer. Interleaved routing chooses the member first, then
the original token selects its physical band. F writes BF16 through URMA
to that band's endpoint and slot. A source publishes no new generation
before its previous Recv. The F output ring and CQ fence period stay at
48 and 16 M blocks for the tested capacities.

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
