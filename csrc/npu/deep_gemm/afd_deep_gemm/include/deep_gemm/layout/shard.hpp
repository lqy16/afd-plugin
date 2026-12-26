#pragma once
#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_moe::split {
// For any n, ceil(d*n/4) is the first token sent to (origin+d)%4.
// d selects a fixed physical band even for unequal live lengths and epochs.
constexpr __aicore__ uint32_t first_row(uint32_t n, uint32_t d) {
    return (n * d + 3u) / 4u;
}
constexpr __aicore__ uint32_t band_rows(uint32_t n, uint32_t d) {
    return first_row(n, d+1) - first_row(n, d);
}
constexpr __aicore__ uint32_t band_of(uint32_t token, uint32_t n) {
    return (token >= first_row(n, 1)) + (token >= first_row(n, 2)) + (token >= first_row(n, 3));
}
constexpr __aicore__ uint32_t band_result(uint32_t token, uint32_t n, uint32_t d, uint32_t expert_slot) {
    return expert_slot * band_rows(n, d) + token - first_row(n, d);
}
} // namespace deep_gemm::mega_moe::split
