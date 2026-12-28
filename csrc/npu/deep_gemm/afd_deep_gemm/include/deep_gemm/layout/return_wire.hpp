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
// Diagnostic branch only. Reserve a private, zeroed region at the end of
// each registration. F serials start at one. Independent A generations are
// interleaved by slot. No wrap and no counters shared between writers.
constexpr uint32_t trace_bytes = 128u << 20;
constexpr uint32_t a_words = 128, f_words = 64, gate_word = 64;
constexpr uint32_t a_generations = trace_bytes / (slots * a_words * 8u);
constexpr uint32_t f_steps = trace_bytes / (f_words * 8u);
struct Command { uint64_t base, tag; uint32_t slot, complete, poll_us, timeout_s; uint64_t timing; };
struct Params {
    uint64_t base;
    uint64_t output[slots], stage[slots], region_bytes;
    uint32_t row_bytes, capacity, mask, jobs;
    uint32_t poll_us, timeout_s;
};
} // namespace dg_return
