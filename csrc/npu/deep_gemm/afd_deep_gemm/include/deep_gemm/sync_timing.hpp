#pragma once

#include <deep_gemm/common.hpp>

// ### PATCH START: local synchronous MegaMoE timing ABI, one writer per row
namespace deep_gemm::mega_moe::timing {

// int64[4, kNumAICores, 16]. Never alias the symmetric payload or peer flags.
// Scalar timestamps use the A5 system counter. The VF writes its own clock
// domain in a separate row, even when it shares the physical AIV with Scalar.
inline constexpr uint32_t kPlanes = 4, kWords = 16;
enum Plane : uint32_t { Cube, Weight, Comm, Metadata };
enum CommonField : uint32_t { Begin, End };
enum CubeField : uint32_t {
    JoinBegin = 2, JoinEnd, WaitInput, WaitLinear1, WaitReuse, Issued, ReadersDone,
    Rows, Rank, TopK, Experts, Shared, Format
};
enum VectorField : uint32_t {
    Tail = 2, Reduced, Remaining, WaitShared, WaitRoute, LongestBegin, LongestEnd,
    SentinelBegin, SentinelEnd, MetadataDone, Retired, LongestPeer, SentinelPeer, MetadataLaunch
};
enum MetadataField : uint32_t {
    VFBegin, Sent, PollTicks, PrefixDone, CountDone, VFEnd, Routes, SendCores,
    CountBegin, CountEnd, CountExpert
};
inline constexpr uint32_t kFormat = 1;

#ifdef AFD_DG_SYNC_TIMING
__aicore__ __forceinline__ uint64_t now() {
    return static_cast<uint64_t>(asc_get_system_cycle());
}

__aicore__ __forceinline__ __gm__ uint64_t* row(__gm__ uint64_t* frame, Plane plane, uint32_t core) {
    return frame + (static_cast<uint32_t>(plane) * kNumAICores + core) * kWords;
}

// Only aggregate on the terminal path. A successful iteration may emit many
// tokens. Never charge its duration to the preceding unsuccessful polls.
struct TailWait {
    uint64_t since = 0, shared = 0, route = 0;
    uint64_t longest_begin = 0, longest_end = 0;
    uint32_t last_peer = ~0u, longest_peer = ~0u;
    bool local = false;

    __aicore__ inline void finish(uint64_t until) {
        if (since == 0)
            return;
        if (local) {
            shared += until - since;
        } else {
            route += until - since;
            if (until - since > longest_end - longest_begin) {
                longest_begin = since;
                longest_end = until;
                longest_peer = last_peer;
            }
        }
        since = 0;
    }

    __aicore__ inline void observe(uint64_t before, bool progressed, bool waiting_shared, uint32_t peer) {
        if (progressed or local != waiting_shared)
            finish(before);
        if (not progressed) {
            if (since == 0)
                since = now();
            local = waiting_shared;
            last_peer = peer;
        }
    }
};
#endif
} // namespace deep_gemm::mega_moe::timing

#ifdef AFD_DG_SYNC_TIMING
#define DG_SYNC_PARAM , __gm__ uint64_t* trace_row
#define DG_SYNC_PASS , trace_row
#define DG_SYNC_WRITE(field, value) asc_store_dev(trace_row + timing::field, static_cast<uint64_t>(value))
#define DG_SYNC_STAMP(field) DG_SYNC_WRITE(field, timing::now())
#else
#define DG_SYNC_PARAM
#define DG_SYNC_PASS
#define DG_SYNC_WRITE(field, value)
#define DG_SYNC_STAMP(field)
#endif
// ### PATCH END: local synchronous MegaMoE timing ABI
