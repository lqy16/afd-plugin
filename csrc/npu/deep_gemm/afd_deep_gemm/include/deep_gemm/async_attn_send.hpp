#pragma once

#include <deep_gemm/comm/async_attn_send.hpp>
#if AFD_DG_URMA_INPUT_STRIPE
#include <deep_gemm/comm/urma.hpp>
#include <deep_gemm/comm/mega_moe.hpp>
#endif

namespace deep_gemm::mega_moe::async_attn_send {
using namespace split;

#if AFD_DG_URMA_INPUT_STRIPE
// One private SQ/CQ per (slot, remote band). The only writes are the
// contiguous X and scale ranges. Never share queues between DBO slots.
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kDescriptorDone{0};
__aicore__ inline void scatter_inputs(layout::SymBuffer sym, uint32_t slot, uint64_t tag,
                                     uint32_t core, __gm__ void* channels) {
    if (core >= kAttention-1)
        return;
    const uint32_t d = core + 1;
    const uint32_t n = rows(tag), count = band_rows(n, d);
    if (count == 0)
        return;
    const uint32_t begin = first_row(n, d), row = core * kBandRows;
    const uint32_t target = (sym.rank_idx + d) % kAttention;
    constexpr uint32_t sf_bytes = kA.config.num_input_sf_pairs * sizeof(int16_t);
    const auto base = local_base(sym);
    const auto off = slot_offset(slot);
    const auto input = base + off;
    // Nova already registers all eight peers. The first three entries in each
    // full peer group are the other A ranks. Use a separate group per slot.
    static_assert(kSlots * (kWorld - 1) <= kNumAICores);
    const uint32_t peer_idx = target < sym.rank_idx ? target : target - 1;
    const uint32_t jetty_idx = slot * (kWorld - 1) + peer_idx;
    using State = urma::State<kAttention>;
    constexpr uint32_t desc = aligned(static_cast<uint32_t>(sizeof(State)), 64u);
    auto state = reinterpret_cast<__ubuf__ State*>(static_cast<uint64_t>(0));
    auto wqes = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(desc));
    using Queue = urma::Jetty<kAttention, 1, 3, kDescriptorDone>;
    Queue jetty(
        state, wqes, channels, sym.rank_idx, jetty_idx);
    assert(state->completed == state->completions);
    jetty.begin_stage(state->head);
    state->head = jetty.write_at(state->head, target, off + kForeign.acts.data.offset + row * kHidden,
        kA.input.acts.data.get_ptr(input, begin * kHidden), count * kHidden);
    state->head = jetty.write_at(state->head, target, off + kForeign.acts.sf.offset + row * sf_bytes,
        kA.input.acts.sf.get_ptr(input, begin * kA.config.num_input_sf_pairs), count * sf_bytes);
    jetty.append_checkpoint(state->head);
    jetty.advance_checkpoint();
    jetty.flush_stage();
    wait<PIPE_MTE3, PIPE_S>(kDescriptorDone, 0);
    asc_sync_data_barrier(DSB_DDR);
    jetty.commit();
    mega_moe::comm::wait_until([&]() __aicore__ { return jetty.poll() == state->completions; },
        [&]() __aicore__ { mega_moe::comm::print_local_timeout(sym.rank_idx); });
}
#endif

// A zero ticket is an explicit shutdown after draining, never an empty replay.
template <uint32_t CP>
__global__ __vector__ void async_attn_send_impl(layout::SymBuffer sym, uint32_t slot, uint64_t tag, __gm__ void* channels) {
    static_assert(CP == 1 || CP == 2 || CP == 4);
    asc_init();
    const auto started = tick_ns();
    const uint32_t core = block_idx;
    if (tag == 0) {
        if (core < kOwners)
            asc_store_dev(&control(peer(sym, kAttention + core))->closed[sym.rank_idx].value, uint64_t{1});
        asc_sync_data_barrier(DSB_DDR);
        return;
    }
    const uint32_t lane = sym.rank_idx * kSlots + slot;
    const auto target = peer(sym, kAttention + core / (kNumAIVs / kOwners));
    asc_vf_call<comm::build_metadata>(dim3(layout::kNumDispatchThreads, 1, 1),
        local_base(sym) + slot_offset(slot), inbox<CP>(target, lane), rows(tag), core);
    constexpr uint32_t kPublished = 12;
#if AFD_DG_URMA_INPUT_STRIPE
    // Reuse the VF scratch only after all metadata has been written. Each
    // scatter core waits for its fenced URMA completion before publication.
    constexpr PipeEvent<PIPE_V, PIPE_S> metadata_done{0};
    notify<PIPE_V, PIPE_S>(metadata_done);
    wait<PIPE_V, PIPE_S>(metadata_done);
    const auto meta_done = tick_ns();
    scatter_inputs(sym, slot, tag, core, channels);
    const auto scatter_done = tick_ns();
    asc_sync_inter_arrive(PIPE_MTE3, kPublished);
#else
    asc_sync_inter_arrive(PIPE_V, kPublished);
#endif
    asc_sync_inter_wait(PIPE_S, kPublished);
    asc_sync_data_barrier(DSB_DDR);
    const auto joined = tick_ns();
    if (core == 0)
        asc_store_dev(&control(local_base(sym))->mail.slot[slot].requested.value, tag);
    if (core < kOwners) {
        auto dst = control(peer(sym, kAttention + core));
        asc_store_dev(&dst->posted[lane].value, tag);
        asc_sync_data_barrier(DSB_DDR);
#if AFD_DG_URMA_INPUT_STRIPE
        const auto posted = tick_ns();
        // Three scatter cores and a metadata-only reference, one line each.
        auto record = timing_a(local_base(sym), slot, tag) + core * 16;
        asc_store_dev(record, tag);
        asc_store_dev(record + 1, started);
        asc_store_dev(record + 2, meta_done);
        asc_store_dev(record + 3, scatter_done);
        asc_store_dev(record + 4, joined);
        asc_store_dev(record + 5, posted);
        asc_sync_data_barrier(DSB_DDR);
#endif
    }
}
} // namespace deep_gemm::mega_moe::async_attn_send
