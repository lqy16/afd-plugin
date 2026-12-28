// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <cstdio>
#include <hccl/hccl_rank_graph.h>

namespace deep_gemm::clos {

// A5 rootinfo assigns ID 1 to CLOS. Layer IDs are not array indices.
// Both the eight-rank AIV queues and the four-rank CCU must use this ID.
inline constexpr uint32_t kLayer = 1;

// Match the fabric benchmark's endpoint fingerprints at initialization.
// Only the endpoint address enters this diagnostic, never the memory token.
inline unsigned long long fingerprint(const EndpointDesc& ep) {
    uint64_t value = 1469598103934665603ull;
    for (unsigned i = 0; i < 16; ++i)
        value = (value ^ static_cast<unsigned char>(ep.commAddr.raws[i])) * 1099511628211ull;
    return value;
}

inline void log_link(const char* engine, uint32_t rank, uint32_t peer, const CommLink& link) {
    std::fprintf(stderr, "DG_LINK %s %u %u %u %u %llx %llx\n", engine, rank, peer, kLayer,
                 unsigned(link.linkAttr.hop), fingerprint(link.srcEndpointDesc), fingerprint(link.dstEndpointDesc));
}

} // namespace deep_gemm::clos
