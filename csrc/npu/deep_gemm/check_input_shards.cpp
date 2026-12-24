// SPDX-License-Identifier: Apache-2.0
// g++ -std=c++20 -O2 -Iafd_deep_gemm/include check_input_shards.cpp -o /tmp/check_input_shards
#include <deep_gemm/layout/async_mega.hpp>
#include <array>
#include <cassert>
#include <cstdio>
using namespace deep_gemm::mega_moe::split;

int main() {
    static_assert(kSlotBytes >= kA.num_aligned_bytes && slot_offset(1) + kSlotBytes <= kBytes);
    static_assert(kCapacity != 4096 || (kFitsScratch && kSlotBytes == kA.num_aligned_bytes));
    static_assert(kForeign.end <= kA.combine_input.offset || kForeign.acts.data.offset >= kA.num_aligned_bytes);
    // Model Send on all lanes, including empty, partial and nonuniform merged inputs.
    std::array<std::array<unsigned, kForeignRows>, kLanes> bands{};
    for (unsigned test = 0; test <= kCapacity; ++test) {
        std::array<unsigned, kLanes> lengths{};
        for (unsigned src = 0; src < kLanes; ++src) {
            const unsigned n = lengths[src] = (test + src * 257) % (kCapacity + 1);
            for (unsigned d = 1; d < kAttention; ++d) {
                const unsigned dest = ((src / kSlots + d) % kAttention) * kSlots + src % kSlots;
                const auto begin = first_row(n,d);
                assert(band_rows(n,d) <= kBandRows);
                for (unsigned j = 0; j < band_rows(n,d); ++j)
                    bands[dest][(d - 1) * kBandRows + j] = src * kCapacity + begin + j;
            }
        }
        for (unsigned src = 0; src < kLanes; ++src) {
            for (unsigned i = 0; i < lengths[src]; ++i) {
                const auto loc = input_location(src, i, lengths[src]);
                assert(loc.lane < kLanes && loc.lane % kSlots == src % kSlots);
                if (i < (lengths[src]+3)/4) {
                    assert(loc.lane == src && loc.row == i);
                } else {
                    assert(loc.lane != src && loc.row < kForeignRows);
                    assert(bands[loc.lane][loc.row] == src * kCapacity + i);
                }
            }
        }
    }
    std::printf("INPUT_SHARDS_OK capacity=%u scratch=%d window=%llu\n", kCapacity, kFitsScratch,
                static_cast<unsigned long long>(kBytes));
}
