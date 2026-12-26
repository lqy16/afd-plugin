cmake_minimum_required(VERSION 3.18)
find_package(ASC REQUIRED)
find_package(AICPU REQUIRED)
project(dg_shard_return LANGUAGES CXX AICPU ASC)
set(CANN "$ENV{ASCEND_HOME_PATH}")
set_source_files_properties(return.aicpu PROPERTIES LANGUAGE AICPU)
add_library(dg_shard_return SHARED ccu.cpp launch.asc return.aicpu)
set_target_properties(dg_shard_return PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(dg_shard_return PRIVATE
  ${CANN}/include/hcomm/ccu ${CANN}/pkg_inc/hcomm/ccu
  ../afd_deep_gemm/include ${CANN}/include ${CANN}/include/hccl ${CANN}/include/hcomm ${CANN}/pkg_inc ${CANN}/pkg_inc/hccl ${CANN}/pkg_inc/hcomm ${CANN}/asc/include/aicpu_api)
target_compile_options(dg_shard_return PRIVATE
  $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510> -O2 -std=c++17)
target_link_directories(dg_shard_return PRIVATE ${CANN}/lib64 ${CANN}/devlib/device)
target_link_libraries(dg_shard_return PRIVATE ascendcl ascendc_runtime runtime hccl hcomm)
