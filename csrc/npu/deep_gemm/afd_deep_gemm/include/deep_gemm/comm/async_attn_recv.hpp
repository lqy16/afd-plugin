#pragma once

#include <deep_gemm/comm/mega_moe.hpp>
#include <deep_gemm/layout/async_mega.hpp>

namespace deep_gemm::mega_moe::async_attn_recv {
using namespace split;

__aicore__ inline void wait_for_return(layout::SymBuffer sym, uint32_t slot, uint64_t tag) {
    const auto mail = &control(local_base(sym))->mail;
    comm::wait_until([&]() __aicore__ {
        if (asc_load_dev(&mail->slot[slot].ready.value) == tag)
            return true;
        const auto error = asc_load_dev(&mail->error.value);
        if (error) {
            __asc_aicore::printf("ShardReturn failed A=%u slot=%u code=%llu\n", sym.rank_idx, slot, error);
            trap();
        }
        comm::backoff();
        return false;
    }, [&]() __aicore__ {
        __asc_aicore::printf("ShardReturn timeout A=%u slot=%u tag=%llu\n", sym.rank_idx, slot, tag);
    });
    asc_sync_data_barrier(DSB_DDR);
}
} // namespace deep_gemm::mega_moe::async_attn_recv
