#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
cd "$(dirname "$0")"/../../../..
export AFD_MAX_MBT=32768 AFD_MBT=32768 NATIVE_MBT=16384 AFD_DG_MERGE_LIMIT=1
export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_SOURCE_ORDER=interleaved AFD_DG_FFN_PROFILE=0
export AFD_INITIAL_GIB=12 AFD_MARGIN_GIB=4 MODEL_PATH=/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1
unset DP_INPUT_LENS DP_BATCH_SIZES
export AFD_RUN_ROOT="$PWD/runs"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p runs
here=recipe/npu/va035/variable
case "$1" in
    check)
        python3 -m py_compile "$here"/*.py
        python3 -B "$here/data.py"
        grep '^ASYNC_BUILD_OK' csrc/npu/deep_gemm/build/va035-four-current/offline.log
        exit ;;
    all) modes="native-apc apc-calibrate apc-jit apc-bench";;
    from-calibrate) modes="apc-calibrate apc-jit apc-bench";;
    from-jit) modes="apc-jit apc-bench";;
    native-apc|apc-calibrate|apc-jit|apc-bench) modes="$1";;
    *) exit 2;;
esac
for mode in $modes; do
    echo BEGIN "$mode" "$(date -Is)" "$(git rev-parse HEAD)"
    bash afd_va035_offline.sh "$mode" inside || exit $?
    echo DONE "$mode" "$(date -Is)"
done
