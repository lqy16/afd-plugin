#pragma once

#include <deep_gemm/layout/async_capacity.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/layout/shard.hpp>
#include <deep_gemm/layout/return_wire.hpp>

namespace deep_gemm::mega_moe::split {

// The HCCL address space has eight endpoints. The GEMM cursor sees the CP
// sources of one logical DP, while expert ownership remains fixed at EP4.
constexpr uint32_t kAttention = 4, kOwners = 4, kWorld = kAttention + kOwners;
constexpr uint32_t kSlots = 2, kLanes = kAttention * kSlots;
constexpr uint32_t kLayers = 40, kLocal = 96, kExperts = kLocal * kOwners;
constexpr uint32_t kTopK = 6, kHidden = 5120, kIntermediate = 2304;
constexpr uint32_t kRoutes = kCapacity * kTopK;
constexpr uint32_t kTicketWords = 5;
constexpr uint32_t kProfileWords = 32;  // Separate int64 record, never part of the peer window.
// VA035 CP1 reserves all eight sources even when a launch claims fewer.
constexpr uint32_t kMergeCapacity = kMaxMbt ? kLanes : 1;
template <uint32_t CP>
inline constexpr uint32_t kSources = CP == 1 ? kMergeCapacity : CP;
constexpr uint32_t kMaxSources = kMergeCapacity > kAttention ? kMergeCapacity : kAttention;
static_assert(kMaxSources * kLocal <= layout::kNumMaxExperts);
static_assert(kMaxSources * kRoutes <= layout::kCountValueMask);
constexpr layout::Workspace kA{{1, 1, 1, kCapacity, kTopK, kHidden, kIntermediate}};
// num_ranks controls prefix width. The scheduler derives local experts via
// num_experts / num_ranks. Preserve the per-source capacity for reverse indices.
template <uint32_t CP>
inline constexpr layout::Workspace kF{{kSources<CP>, kSources<CP> * kLocal, 0, kCapacity, kTopK, kHidden, kIntermediate}};
constexpr bool valid_width(uint32_t width) { return width == 1 || width == 2 || width == 4; }
// Keep the production 4K ticket layout. Wider builds also encode the merged
// group row count, up to 8 * 65536. Generation always occupies bits 32..63.
constexpr uint32_t kMaxRows = kCapacity * kMaxSources;
constexpr uint32_t kRowBits = kMaxRows <= UINT16_MAX ? 16 : (kMaxRows < (1u << 19) ? 19 : 20);
constexpr uint32_t kRowMask = (1u << kRowBits) - 1;
static_assert(kCapacity > 0 && kCapacity <= 65536 && kMaxRows <= kRowMask);
static_assert(kLayers <= (1u << (32 - kRowBits)));
static_assert(kRoutes < (1u << 24) && kLayers <= UINT16_MAX);
static_assert(kExperts % kNumAIVs == 0 && kNumAIVs % kOwners == 0);

// Lane identity is implicit in each doorbell. Exact equality includes the
// layer and row count, even when the two DBO slots issue the same generation.
constexpr __aicore__ uint64_t ticket(uint32_t generation, uint32_t layer, uint32_t rows) {
    return (uint64_t{generation} << 32) | (layer << kRowBits) | rows;
}
constexpr __aicore__ uint32_t generation(uint64_t value) { return value >> 32; }
constexpr __aicore__ uint32_t layer(uint64_t value) { return static_cast<uint32_t>(value) >> kRowBits; }
constexpr __aicore__ uint32_t rows(uint64_t value) { return value & kRowMask; }

// Logical queue order: (DP, slot). Physical order: (A rank, slot).
template <uint32_t CP>
constexpr __aicore__ uint32_t physical_lane(uint32_t logical, uint32_t member) {
    return ((logical / kSlots) * CP + member) * kSlots + logical % kSlots;
}

struct alignas(kL2SectorBytes) Flag { uint64_t value; };

struct Control {
    dg_return::Mailbox mail; // Must be first; also consumed by AICPU.
    Flag posted[kLanes];        // F: producer owns one cell until its matching done
    Flag closed[kAttention];
    Flag consumed[kLanes];      // F: physical tags retained for per-member acknowledgements
    Flag claim_step;
    uint64_t selected;          // anchor generation, common layer, sum of member rows
    uint32_t lane;              // logical CP queue or packed dynamic selection
    uint32_t next;
};

// Separate per-lane metadata from F's reusable computation scratch. Even a
// duplicate expert in every slot of every row fits (masked -1 is not routed).
struct Inbox {
    alignas(kL2SectorBytes) uint32_t count[kLocal];
    alignas(kL2SectorBytes) uint64_t record[kLocal][kRoutes];
};

constexpr uint64_t kStart = aligned(sizeof(Control), 512ull);
template <uint32_t CP>
inline constexpr uint64_t kInboxOffset = kStart + kF<CP>.num_aligned_bytes;
template <uint32_t CP>
inline constexpr uint64_t kFBytes = kInboxOffset<CP> + kLanes * sizeof(Inbox);
// Send retains the original input for the shared expert. The other three A
// ranks write disjoint FP8 + SF bands into this slot's unused routed scratch.
// Combine and shared-expert buffers are not part of the scratch region.
static_assert(kAttention == 4 && kCapacity % kAttention == 0);
constexpr uint32_t kBandRows = kCapacity / kAttention;
constexpr uint32_t kForeignRows = kBandRows * (kAttention - 1);
struct InputLocation {
    uint32_t lane, row;
};
constexpr uint32_t kBandRoutes = kBandRows * kTopK;
static_assert(__builtin_offsetof(Control, mail) == 0);
static_assert(kOwners == dg_return::owners && kSlots == dg_return::slots && kAttention == dg_return::peers + 1);
// Dispatch and Combine have the same physical owner and DBO slot.
constexpr __aicore__ InputLocation input_location(uint32_t source, uint32_t token, uint32_t n) {
    const uint32_t d = band_of(token, n);
    return {(source + d * kSlots) % kLanes,
            d ? (d - 1) * kBandRows + token - first_row(n, d) : token};
}
struct ForeignInput {
    uint64_t end;
    layout::Workspace::FP8Buffer acts;
    constexpr __aicore__ ForeignInput(uint64_t start): end(start), acts(end, kForeignRows, kHidden) {}
};
constexpr ForeignInput kInScratch(kA.routed.l1_acts.data.offset);
constexpr bool kFitsScratch = kInScratch.end <= kA.combine_input.offset;
constexpr ForeignInput kForeign(kFitsScratch ? kA.routed.l1_acts.data.offset : kA.num_aligned_bytes);
// Reuse R10's local stage. On a larger build append it to the registered
// window, so both operands of every AI CPU READ are in HCCL memory.
constexpr uint64_t kStageBytes = uint64_t{kForeignRows} * kTopK * kHidden * sizeof(uint16_t);
constexpr uint64_t kTail = aligned(kForeign.end, layout::kNumBufferAlignmentBytes);
constexpr bool kInlineStage = kFitsScratch && kTail + kStageBytes <= kA.combine_input.offset;
constexpr uint64_t kStageOffset = kInlineStage ? kTail : (kFitsScratch ? kA.num_aligned_bytes : kTail);
constexpr uint64_t kSlotBytes = kInlineStage ? kA.num_aligned_bytes :
    aligned(kStageOffset + kStageBytes, layout::kNumBufferAlignmentBytes);
static_assert(kForeign.end <= kStageOffset && kStageOffset + kStageBytes <= kSlotBytes);
constexpr uint64_t kABytes = kStart + kSlots * kSlotBytes;
constexpr uint64_t kMaxFBytes = kFBytes<1> > kFBytes<4> ? kFBytes<1> : kFBytes<4>;
constexpr uint64_t kTimingBase = aligned(kABytes > kMaxFBytes ? kABytes : kMaxFBytes, 2ull << 20);
static_assert(kFBytes<1> <= kTimingBase && kFBytes<2> <= kTimingBase && kFBytes<4> <= kTimingBase);
constexpr uint64_t kBytes = kTimingBase + dg_return::trace_bytes;
constexpr __aicore__ uint64_t slot_offset(uint32_t slot) {
    return kStart + slot * kSlotBytes;
}

#ifdef __CCE__
using GM = __gm__ uint8_t*;
__aicore__ inline GM local_base(layout::SymBuffer sym) {
    return __builtin_bit_cast(GM, static_cast<uint64_t>(sym.base));
}
__aicore__ inline uint64_t tick_ns() { return static_cast<uint64_t>(asc_get_system_cycle()); }
__aicore__ inline __gm__ uint64_t* timing_a(GM base, uint32_t slot, uint64_t tag) {
    return reinterpret_cast<__gm__ uint64_t*>(base + kTimingBase) +
           ((generation(tag) - 1) * kSlots + slot) * dg_return::a_words;
}
__aicore__ inline GM peer(layout::SymBuffer sym, uint32_t rank) {
    const auto offset = asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(sym.offsets) + rank);
    return __builtin_bit_cast(GM, static_cast<uint64_t>(sym.base) + offset);
}
__aicore__ inline __gm__ Control* control(GM base) {
    return reinterpret_cast<__gm__ Control*>(base);
}
template <uint32_t CP>
__aicore__ inline __gm__ Inbox* inbox(GM base, uint32_t lane) {
    return reinterpret_cast<__gm__ Inbox*>(base + kInboxOffset<CP>) + lane;
}
#endif

} // namespace deep_gemm::mega_moe::split
