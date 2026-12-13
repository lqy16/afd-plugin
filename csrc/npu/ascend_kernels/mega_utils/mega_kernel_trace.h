/*
 * SPDX-License-Identifier: MIT
 * Description: Record a single A5 core's timestamps in the local rankSync window.
 * Create: 2026-12-13
 * Note: Offsets are relative to rankSync, after the exception dump area.
 * History: 2026-12-13 add kernel timing for the asynchronous Mega operators.
 */
#pragma once

#include "kernel_operator.h"

namespace AfdMegaTrace {
using namespace AscendC;

constexpr uint32_t TRACE_OFFSET = 4096;
constexpr uint32_t CURSOR_OFFSET = 12288 - sizeof(int32_t);
constexpr uint32_t PAIR_TICKS = 7;
constexpr uint32_t FFN_SLOTS = 128;

__aicore__ inline uint64_t Begin()
{
    if constexpr (g_coreType == AIV) {
        if (GetBlockIdx() == 0U) {
            return GetSystemCycle();
        }
    }
    return 0;
}

struct Record {
    uint64_t start = 0;
    uint64_t t1 = 0;
    uint64_t t2 = 0;
    uint32_t routes = 0;

    // A single stream reclaims the preceding Send's ticket before the next Send.
    __aicore__ inline void Send(GM_ADDR window, uint32_t layer) const
    {
        const uint64_t end = GetSystemCycle();
        auto* cursor = reinterpret_cast<__gm__ int32_t*>(window + CURSOR_OFFSET);
        uint32_t slot = static_cast<uint32_t>(ReadGmByPassDCache(cursor)) % 128U;
        if (layer == 0U && slot > 1U) {
            slot = 0;
        }
        auto* row = reinterpret_cast<__gm__ uint64_t*>(window + TRACE_OFFSET) + slot * PAIR_TICKS;
        WriteGmByPassDCache(row, start);
        WriteGmByPassDCache(row + 1, t1);
        WriteGmByPassDCache(row + 2, t2);
        WriteGmByPassDCache(row + 3, end);
        WriteGmByPassDCache(cursor, static_cast<int32_t>(slot + 1U));
        dsb(mem_dsb_t::DSB_DDR);
    }

    __aicore__ inline void Recv(GM_ADDR window) const
    {
        const uint64_t end = GetSystemCycle();
        auto* cursor = reinterpret_cast<__gm__ int32_t*>(window + CURSOR_OFFSET);
        const uint32_t slot = (ReadGmByPassDCache(cursor) - 1U) % 128U;
        auto* row = reinterpret_cast<__gm__ uint64_t*>(window + TRACE_OFFSET) + slot * PAIR_TICKS;
        WriteGmByPassDCache(row + 4, start);
        WriteGmByPassDCache(row + 5, t1);
        WriteGmByPassDCache(row + 6, end);
        dsb(mem_dsb_t::DSB_DDR);
    }

    __aicore__ inline void Ffn(GM_ADDR window, uint32_t dp) const
    {
        const uint64_t end = GetSystemCycle();
        auto* cursor = reinterpret_cast<__gm__ int32_t*>(window + CURSOR_OFFSET);
        const uint32_t slot = static_cast<uint32_t>(ReadGmByPassDCache(cursor)) % FFN_SLOTS;
        auto* row = reinterpret_cast<__gm__ uint64_t*>(window + TRACE_OFFSET) + slot * 5U;
        WriteGmByPassDCache(row, start);
        WriteGmByPassDCache(row + 1, t1);
        WriteGmByPassDCache(row + 2, t2);
        WriteGmByPassDCache(row + 3, end);
        WriteGmByPassDCache(row + 4, (static_cast<uint64_t>(routes) << 32U) | dp);
        WriteGmByPassDCache(cursor, static_cast<int32_t>((slot + 1U) % FFN_SLOTS));
        dsb(mem_dsb_t::DSB_DDR);
    }
};
} // namespace AfdMegaTrace
