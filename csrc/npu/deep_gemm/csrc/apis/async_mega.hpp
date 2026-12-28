#pragma once

#include "async_attn_send.hpp"
#include "async_mega_ffn.hpp"
#include "async_attn_recv.hpp"

namespace deep_gemm::mega_moe::split {

static void register_apis(py::module_& m) {
    py::class_<Endpoint>(m, "_AsyncEndpoint", py::module_local())
        .def(py::init<uint32_t, const std::string&, float, uint32_t>())
        .def("init_urma", &Endpoint::init_urma)
        .def("return_args", [](Endpoint& ep, uint32_t jobs, uint32_t delay, uint32_t timeout) {
            dg_return::Params p{};
            p.base = reinterpret_cast<uint64_t>(ep.handle.buffer.data_ptr());
            p.region_bytes = kBytes;
            p.row_bytes = kTopK * kHidden * sizeof(uint16_t);
            p.capacity = kCapacity;
            p.mask = kRowMask;
            for (uint32_t i = 0; i < kSlots; ++i) {
                p.output[i] = slot_offset(i) + kA.combine_input.offset;
                p.stage[i] = slot_offset(i) + kStageOffset;
            }
            DJ_HOST_ASSERT(ep.rank < kAttention && timeout > 0 && timeout <= 300 && delay <= 10000);
            p.jobs = jobs;
            p.poll_us = delay;
            p.timeout_s = timeout;
            return py::bytes(reinterpret_cast<const char*>(&p), sizeof(p));
        })
        .def("timing", [](Endpoint& ep) {
            return slice_buffer(ep.handle.buffer, kTimingBase, {dg_return::trace_bytes / 8}, torch::kInt64);
        })
        .def("return_state", [](Endpoint& ep) {
            DJ_HOST_ASSERT(ep.rank < kAttention);
            dg_return::Mailbox m{};
            DJ_ACL_CHECK(aclrtMemcpy(&m, sizeof(m), ep.handle.buffer.data_ptr(), sizeof(m), ACL_MEMCPY_DEVICE_TO_HOST));
            return py::make_tuple(m.slot[0].ready.value,m.slot[1].ready.value,m.error.value);
        })
        .def("inputs", &Endpoint::inputs)
        .def("bind", &Endpoint::bind)
        .def("send", &async_attn_send::send)
        .def("set_merge_limit", &Endpoint::set_merge_limit)
        .def_readwrite("interleaved", &Endpoint::interleaved)
        .def("ffn", &async_mega_ffn::step, py::arg("serial"), py::arg("receipt"), py::arg("profile") = py::none())
        .def("recv", &async_attn_recv::recv);
    m.attr("_async_dims") = py::make_tuple(kAttention, kOwners, kSlots, kCapacity, kLayers,
                                           kHidden, kTopK, kLocal, kBytes, kTicketWords);
    m.attr("_async_profile_words") = kProfileWords;
    m.attr("_async_max_mbt") = kMaxMbt;
    m.attr("_async_merge_capacity") = kMergeCapacity;
    m.attr("_async_return_on_idle") = kReturnOnIdle;
    m.attr("_async_workspace_bytes") = py::make_tuple(kABytes, kFBytes<1>, kFBytes<2>, kFBytes<4>);
    m.def("_async_ticket", &ticket);
    m.def("_precompile_async", [](const std::string& version, const std::string& root, int arch, uint32_t width, bool urma, bool profile) {
        DJ_HOST_ASSERT(arch > 0 && valid_width(width) && urma);
        auto compiler = make_jit(version, root, arch);
        py::dict entries;
        for (const auto& [name, code] : {
                std::pair{"async_attn_send", async_attn_send_source(width, urma)},
                std::pair{"async_mega_ffn", async_mega_ffn_source(width, urma, profile)},
                std::pair{"async_attn_recv", async_attn_recv_source(width)}}) {
            try {
                entries[name] = compiler->compile_without_load(name, code).string();
            } catch (const std::exception& e) {
                entries[name] = py::none();
                std::fprintf(stderr, "COMPILE_FAILED %s %s\n", name, e.what());
            }
        }
        for (const auto& entry : entries)
            DJ_HOST_ASSERT(!entry.second.is_none(), "One or more split kernels failed, see COMPILE_FAILED");
        return entries;
    });
}

} // namespace deep_gemm::mega_moe::split
