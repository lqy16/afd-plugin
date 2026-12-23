#pragma once

#include <deep_gemm/comm/async_attn_send.hpp>

namespace deep_gemm::mega_moe::async_attn_send {
using namespace split;

// The original local view stays intact for shared GEMMs. Only three
// quarters of the rows need one A-to-A transfer, independent of TopK.
__aicore__ inline void scatter_inputs(layout::SymBuffer sym, uint32_t slot, uint32_t count, uint32_t core) {
    constexpr uint32_t stages = 3;
    constexpr uint32_t pairs = kA.config.num_input_sf_pairs;
    constexpr ub_ptr<float8_e4m3_t> x(1, kHidden);
    constexpr ub_ptr<int16_t> sf(1, pairs, x.offset(stages));
    static_assert(sf.offset(stages) <= UBSizeBytes);
    constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> empty{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> full{0};
    const auto input = local_base(sym) + slot_offset(slot);
    GM dest[kAttention];
    #pragma unroll
    for (uint32_t a = 0; a < kAttention; ++a)
        dest[a] = peer(sym, a) + slot_offset(slot);

    notify<PIPE_MTE3, PIPE_MTE2, stages>(empty);
    uint32_t stage = 0;
    for (uint32_t token = core; token < count; token += kNumAIVs) {
        const uint32_t target = stripe_rank(sym.rank_idx, token);
        if (target == sym.rank_idx)
            continue;
        const uint32_t row = foreign_row(token);
        wait<PIPE_MTE3, PIPE_MTE2>(empty, stage);
        copy_gm_to_ub(x[stage], kA.input.acts.data.get_ptr(input, token * kHidden), kHidden);
        copy_gm_to_ub(sf[stage], kA.input.acts.sf.get_ptr(input, token * pairs), pairs * sizeof(int16_t));
        notify<PIPE_MTE2, PIPE_MTE3>(full, stage);
        wait<PIPE_MTE2, PIPE_MTE3>(full, stage);
        copy_ub_to_gm(kForeign.acts.data.get_ptr(dest[target], row * kHidden), x[stage].ptr(),
                      1, kHidden, kHidden, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        copy_ub_to_gm(kForeign.acts.sf.get_ptr(dest[target], row * pairs), sf[stage].ptr(),
                      1, pairs, pairs * sizeof(int16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        notify<PIPE_MTE3, PIPE_MTE2>(empty, stage);
        stage = (stage + 1) % stages;
    }
    wait<PIPE_MTE3, PIPE_MTE2, stages>(empty);
}

// A zero ticket is an explicit shutdown after draining, never an empty replay.
template <uint32_t CP>
__global__ __vector__ void async_attn_send_impl(layout::SymBuffer sym, uint32_t slot, uint64_t tag) {
    static_assert(CP == 1 || CP == 2 || CP == 4);
    asc_init();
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
    // Reuse the metadata VF's UB only after it retires. Every AIV, even
    // one with zero rows, joins after its remote MTE3 stores are complete.
    constexpr PipeEvent<PIPE_V, PIPE_S> metadata_done{0};
    notify<PIPE_V, PIPE_S>(metadata_done);
    wait<PIPE_V, PIPE_S>(metadata_done);
    scatter_inputs(sym, slot, rows(tag), core);
    constexpr uint32_t kPublished = 12;
    asc_sync_inter_arrive(PIPE_MTE3, kPublished);
    asc_sync_inter_wait(PIPE_S, kPublished);
    asc_sync_data_barrier(DSB_DDR);
    if (core < kOwners) {
        auto dst = control(peer(sym, kAttention + core));
        asc_store_dev(&dst->posted[lane].value, tag);
        asc_sync_data_barrier(DSB_DDR);
    }
}
} // namespace deep_gemm::mega_moe::async_attn_send
