// SPDX-License-Identifier: Apache-2.0
// The AI CPU owns the readiness protocol on both DBO slots.
// The CCU performs each UBC_CTP READ, not the AICPU_TS BatchGet engine.
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hcomm/hcomm_res.h>
#include <hccl/hccl_res.h>
#include <deep_gemm/layout/return_wire.hpp>
#include "ccu_kernel.hpp"
#include "../csrc/backends/clos.hpp"
#include <cstdio>
#include <memory>

using namespace dg_return;
extern "C" int DgLaunchShardReturn(void*, uint64_t, aclrtStream);
#define CHECK(expr) do { int rc=(expr); if (rc) { \
    std::fprintf(stderr, "CCU return %s rc=%d\n", #expr, rc); return rc; } } while (0)

namespace {
struct Transfers {
    ChannelHandle channels[peers]{};
    CcuKernelHandle kernel{};
    ThreadHandle thread{};
    uint64_t remote[peers]{}, remote_key[peers]{};
};

// Each slot owns one CCU mission. Put all peer reads into that same
// mission. Collect all hardware completion events before releasing the stream.
constexpr unsigned fields=4;
constexpr unsigned words=1+fields*peers;
CcuResult read_bands(CcuKernelArg arg) {
    namespace ccu=hcomm::ccu;
    const auto* channels=static_cast<const ChannelHandle*>(arg);
    ccu::Variable dst_key,dst[peers],src[peers],src_key[peers],bytes[peers];
    ccu::LocalAddr local[peers];
    ccu::RemoteAddr remote[peers];
    ccu::Event done[peers];
#define DG_CCU_CALL(expr) do { auto rc=(expr); if(rc!=CCU_SUCCESS) return rc; } while(0)
    DG_CCU_CALL(ccu::LoadArg(dst_key,0));
    for (unsigned i=0;i<peers;++i) {
        DG_CCU_CALL(ccu::LoadArg(dst[i],1+i*fields));
        DG_CCU_CALL(ccu::LoadArg(src[i],2+i*fields));
        DG_CCU_CALL(ccu::LoadArg(src_key[i],3+i*fields));
        DG_CCU_CALL(ccu::LoadArg(bytes[i],4+i*fields));
    }
    for (unsigned i=0;i<peers;++i) {
        local[i].addr=dst[i];
        local[i].token=dst_key;
        remote[i].addr=src[i];
        remote[i].token=src_key[i];
        CCU_IF(bytes[i]!=0) {
            DG_CCU_CALL(ccu::Read(channels[i],local[i],remote[i],bytes[i],done[i],1));
        }
    }
    for (unsigned i=0;i<peers;++i) {
        CCU_IF(bytes[i]!=0) {
            DG_CCU_CALL(ccu::EventWait(done[i],1));
        }
    }
#undef DG_CCU_CALL
    return CCU_SUCCESS;
}
struct Service {
    HcclComm comm{};
    ~Service() { if (comm) HcclCommDestroy(comm); }
    Params p;
    uint64_t key{};
    aclrtStream streams[slots]{};
    Transfers links[slots]{};
};
struct DeviceTemp {
    void* ptr = nullptr;
    ~DeviceTemp() { if (ptr) aclrtFree(ptr); }
};
template<class T>
int gather(HcclComm comm, aclrtStream stream, T& local, T (&all)[4]) {
    DeviceTemp tmp;
    constexpr size_t stride = (sizeof(T)+255)&~size_t(255);
    CHECK(aclrtMalloc(&tmp.ptr,5*stride,ACL_MEM_MALLOC_NORMAL_ONLY));
    auto dst=static_cast<unsigned char*>(tmp.ptr)+stride;
    CHECK(aclrtMemcpy(tmp.ptr,sizeof(T),&local,sizeof(T),ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(HcclAllGather(tmp.ptr,dst,sizeof(T),HCCL_DATA_TYPE_UINT8,comm,stream));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(all,sizeof(all),dst,sizeof(all),ACL_MEMCPY_DEVICE_TO_HOST));
    return 0;
}

int setup(Service& svc, HcclComm comm, unsigned rank, unsigned slot, unsigned x,
          ThreadHandle thread, uint64_t (&remote)[4][2]) {
    const unsigned other=rank^x, d=(other+4-rank)%4;
    auto& h=svc.links[slot];
    h.thread=thread;
    CommLink* links=nullptr;
    uint32_t count=0;
    CHECK(HcclRankGraphGetLinks(comm,deep_gemm::clos::kLayer,rank,other,&links,&count));
    unsigned j=0;
    while (j<count && links[j].linkAttr.linkProtocol!=COMM_PROTOCOL_UBC_CTP) ++j;
    if (j==count) {
        std::fprintf(stderr, "Missing CLOS UBC_CTP link from %u to %u for ShardReturn\n", rank, other);
        return -4;
    }
    HcclChannelDesc desc{};
    CHECK(HcclChannelDescInit(&desc,1));
    desc.remoteRank=other;
    desc.notifyNum=8;
    desc.channelProtocol=COMM_PROTOCOL_UBC_CTP;
    desc.localEndpoint=links[j].srcEndpointDesc;
    desc.remoteEndpoint=links[j].dstEndpointDesc;
    CHECK(HcclChannelAcquire(comm,COMM_ENGINE_CCU,&desc,1,&h.channels[d-1]));
    deep_gemm::clos::log_link("CCU", rank, other, links[j]);
    h.remote[d-1]=remote[other][0];
    h.remote_key[d-1]=remote[other][1];
    return h.remote[d-1] ? 0 : -6;
}
} // namespace

extern "C" int DgOpenCcu(void** out, const Params* p, uint32_t rank, const char** names,
                         aclrtStream* streams) {
    if (!out || !p || rank>=4 || !names || !streams) return -1;
    auto service=std::make_unique<Service>();
    service->p=*p;
    HcclComm bootstrap{};
    CHECK(HcclCommGetHandleWithName(names[0],&bootstrap));
    HcclRootInfo root{}, roots[4]{};
    if (rank==0) CHECK(HcclGetRootInfo(&root));
    CHECK(gather(bootstrap,streams[0],root,roots));
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    // HcclCommConfig uses HcclAccelerator (DEFAULT, HOSTCPU_TS, AICPU_TS,
    // AIV, AIV_ONLY, CCU_MS, CCU_SCHED), not the runtime query enum.
    constexpr uint32_t ccuSched=6;
    config.hcclOpExpansionMode=ccuSched;
    config.hcclBufferSize=48;
    CHECK(HcclCommInitRootInfoConfig(4,&roots[0],rank,&config,&service->comm));
    auto comm=service->comm;
    CcuInsHandle instance{};
    uint32_t instances=0;
    CHECK(HcclCommQueryCcuIns(comm,&instance,&instances));
    if (instances!=1) return -5;
    if (rank==0) std::puts("CCU_INSTANCE_OK explicit=6 domains=1");
    CHECK(HcommCcuGetMemToken(p->base,p->region_bytes,&service->key));
    uint64_t local[]={p->base,service->key}, remote[4][2]{};
    CHECK(gather(bootstrap,streams[0],local,remote));
    for (unsigned s=0;s<slots;++s) {
        service->streams[s]=streams[s];
        ThreadHandle thread{};
        CHECK(HcclThreadAcquireWithStream(comm,COMM_ENGINE_CCU,streams[s],0,&thread));
        for (unsigned x=1;x<=peers;++x) {
            CHECK(setup(*service,comm,rank,s,x,thread,remote));
        }
    }
    CHECK(HcommCcuKernelRegisterStart(instance));
    for (unsigned s=0;s<slots;++s) {
        auto& h=service->links[s];
        const void* args[]={h.channels};
        char name[32];
        std::snprintf(name,sizeof(name),"ShardRead%u",s);
        CHECK(HcommCcuKernelRegister(instance,0,name,reinterpret_cast<void*>(read_bands),args,1,&h.kernel));
    }
    CHECK(HcommCcuKernelRegisterEnd(instance));
    if (rank==0) std::puts("CCU_KERNELS_OK streams=2 kernels=2");
    *out=service.release();
    return 0;
}
extern "C" void DgClose(Service* serv) { delete serv; }
extern "C" int DgPost(Service* serv, uint32_t s, uint64_t tag, aclrtStream stream,
                      uint32_t poll_us, uint32_t timeout_s) {
    if (!serv || s>=slots || !stream || serv->streams[s]!=stream) return -1;
    const auto& p=serv->p;
    const uint32_t n=tag&p.mask;
    if (n>p.capacity || !(tag>>32)) return -2;
    if ((tag >> 32) > a_generations || p.region_bytes < trace_bytes) return -7;
    const auto offset = (((tag >> 32) - 1) * slots + s) * a_words + gate_word;
    Command gate{p.base,tag,s,0,poll_us,timeout_s,p.base+p.region_bytes-trace_bytes+8*offset};
    CHECK(DgLaunchShardReturn(&gate,sizeof(gate),stream));
    const uint64_t band=uint64_t(p.capacity/4)*p.row_bytes;
    auto& h=serv->links[s];
    uint64_t task[words]={serv->key};
    for (unsigned i=0;i<peers;++i) {
        const unsigned d=i+1;
        const uint32_t len=((d+1)*n+3)/4-(d*n+3)/4;
        const uint64_t bytes=uint64_t(len)*p.row_bytes;
        const uint64_t src=p.output[s]+d*band, dst=p.stage[s]+i*band;
        if (src+bytes>p.region_bytes || dst+bytes>p.region_bytes) return -3;
        task[1+i*fields]=p.base+dst;
        task[2+i*fields]=h.remote[i]+src;
        task[3+i*fields]=h.remote_key[i];
        task[4+i*fields]=bytes;
    }
    // Keep a single READ below 256 MiB even for large prefill windows.
    constexpr uint64_t limit=240ull*1024*1024;
    const uint64_t span=uint64_t((n+3)/4)*p.row_bytes;
    for (uint64_t off=0; n>1 && off<span; off+=limit) {
        uint64_t packet[words]={serv->key};
        for (unsigned i=0;i<peers;++i) {
            const auto idx=i*fields;
            const auto available=task[4+idx];
            if (off>=available) continue;
            const auto remaining=available-off;
            packet[1+idx]=task[1+idx]+off;
            packet[2+idx]=task[2+idx]+off;
            packet[3+idx]=task[3+idx];
            packet[4+idx]=remaining>limit ? limit : remaining;
        }
        CHECK(HcommCcuKernelLaunch(h.thread,h.kernel,packet,words));
    }
    gate.complete=1;
    CHECK(DgLaunchShardReturn(&gate,sizeof(gate),stream));
    return 0;
}
