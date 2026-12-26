// CPU-only address and interval checks for the uninstrumented four-op build.
#include <deep_gemm/layout/async_mega.hpp>
#include <cassert>
#include <cstdio>
using namespace deep_gemm::mega_moe::split;

int main() {
    static_assert(kSlots == 2 && kAttention == 4 && kTopK == 6);
    static_assert(kCapacity != 4096 || (kInlineStage && kBytes == 1110ull * 1024 * 1024));
    static_assert(kStageBytes == uint64_t(kBandRoutes) * 3 * kHidden * 2);
    for (unsigned n = 0; n <= kCapacity; ++n) {
        unsigned total = 0;
        for (unsigned d = 0; d < 4; ++d) {
            const auto length = band_rows(n,d);
            assert(length <= kBandRows && first_row(n,d) == total);
            assert(length == ((d+1)*n+3)/4 - (d*n+3)/4);
            total += length;
            unsigned sources = 0;
            for (unsigned shard = 0; shard < 4; ++shard)
                sources |= 1u << ((shard + 4 - d) % 4);
            assert(sources == 15);
        }
        assert(total == n);
        for (unsigned token = 0; token < n; ++token) {
            const auto d = band_of(token,n);
            const auto row = token-first_row(n,d);
            assert(row < band_rows(n,d));
            if (d) assert((d-1)*kBandRows+row < kForeignRows);
            for (unsigned slot=0;slot<kTopK;++slot) {
                auto within = band_result(token,n,d,slot);
                assert(within == slot*band_rows(n,d)+row);
                assert(within < kTopK*band_rows(n,d));
                assert(d*kBandRoutes+within < kRoutes);
                if (d) assert((d-1)*kBandRoutes+within < kForeignRows*kTopK);
            }
        }
    }
    printf("ADDRESS_OK cap=%u bytes=%llu stage=%llu\n",kCapacity,(unsigned long long)kBytes,(unsigned long long)kStageBytes);
}
