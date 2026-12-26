#pragma once
#include <ccu/ccu_primitives.hpp>
#include <ccu/ccu_launch.h>
#include <ccu/ccu_res.h>
#include <hccl/hccl_ccu_res.h>

// Submit a single remote-to-local copy to the communication engine. No remote
// data-path participation: registration and address exchange happen at startup.
namespace dg_ccu {
namespace ccu = hcomm::ccu;
inline CcuResult read_kernel(CcuKernelArg arg) {
    const auto channel = *static_cast<const ChannelHandle*>(arg);
    ccu::Variable dst, dst_key, src, src_key, bytes;
    ccu::LocalAddr local;
    ccu::RemoteAddr remote;
    ccu::Event done;
#define RETURN_IF_FAIL(expr) do { auto rc=(expr); if (rc!=CCU_SUCCESS) return rc; } while(0)
    RETURN_IF_FAIL(ccu::LoadArg(dst,0));
    RETURN_IF_FAIL(ccu::LoadArg(dst_key,1));
    RETURN_IF_FAIL(ccu::LoadArg(src,2));
    RETURN_IF_FAIL(ccu::LoadArg(src_key,3));
    RETURN_IF_FAIL(ccu::LoadArg(bytes,4));
    local.addr=dst;
    local.token=dst_key;
    remote.addr=src;
    remote.token=src_key;
    RETURN_IF_FAIL(ccu::Read(channel,local,remote,bytes,done,1));
    RETURN_IF_FAIL(ccu::EventWait(done,1));
#undef RETURN_IF_FAIL
    return CCU_SUCCESS;
}
} // namespace dg_ccu
