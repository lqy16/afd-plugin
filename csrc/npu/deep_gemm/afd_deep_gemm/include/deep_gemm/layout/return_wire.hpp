#pragma once
#include <stdint.h>

// One wire header shared by the AICPU, host and both device engines.
// No runtime types here. A slot is only recycled after its Recv event.
namespace dg_return {
constexpr uint32_t owners = 4, peers = 3, slots = 2;
struct alignas(128) Flag { uint64_t value; };
struct Slot {
    Flag requested;
    Flag ready;
    Flag granted;
};
struct Mailbox {
    Flag done[slots][owners];
    Slot slot[slots];
    Flag stop;
    Flag error;
};
struct Command { uint64_t base, tag; uint32_t slot, complete, poll_us, timeout_s; };
struct Params {
    uint64_t base;
    uint64_t output[slots], stage[slots], region_bytes;
    uint32_t row_bytes, capacity, mask, jobs;
    uint32_t poll_us, timeout_s;
};
} // namespace dg_return
