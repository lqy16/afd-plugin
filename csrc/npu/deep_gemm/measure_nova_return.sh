#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run via the relay's --npu path. The reference checkout remains read-only.
set -eo pipefail
cd "$(dirname "$0")"
source ./env.sh
set -u
reference=$(realpath "${1:?Nova 74ce8f70 checkout with AFD_MAX_MBT=65536}")
shift
test "$(git -C "$reference" rev-parse HEAD)" = 74ce8f7029a3809d383fbec0fd37815f923b0598
git -C "$reference" diff --exit-code HEAD -- csrc/npu/deep_gemm
old=$(realpath "$reference/csrc/npu/deep_gemm/build/va035-current")
new=$(realpath build/va035-four-current)
for dir in "$old" "$new";do
    test -s "$dir/offline.log"
    grep -q 'ASYNC_BUILD_OK' "$dir/offline.log"
done
test -s "$new/build/return-ccu/libdg_shard_return.so"
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONUNBUFFERED=1 TASK_QUEUE_ENABLE=0
export HCCL_NPU_SOCKET_PORT_RANGE=auto AFD_DG_FFN_PROFILE=0 AFD_DG_MERGE_LIMIT=1
export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_SOURCE_ORDER=interleaved PYTHONSAFEPATH=1
unset ASCEND_LAUNCH_BLOCKING
run=$(mktemp -d "$PWD/build/return_cmp.XXXXXXXX")
echo "RUN_DIR=$run"
root=$PWD
runner=${NOVA_RUNNER_DIR:-$root}
env_path=${PYTHONPATH:-}
cd "$run"
export ASCEND_PROCESS_LOG_PATH="$run/logs" ASCEND_GLOBAL_LOG_LEVEL=2
mkdir -p logs
function run_return_case() {
    local variant=$1 cp=$2 ranks=8
    export HCCL_BUFFSIZE=1600
    unset HCCL_OP_EXPANSION_MODE
    if [[ $variant == oracle ]];then
        ranks=4
        export DG_JIT_CACHE_DIR="$run/image:/opt/deep-build-cache/dg_jit"
        export PYTHONPATH="$runner:$root:$env_path"
    else
        export AFD_DG_ROOT=$old
        if [[ $variant == four ]];then export AFD_DG_ROOT=$new;fi
        export DG_JIT_CACHE_DIR=$(sed -n 's/^OFFLINE_CACHE=//p' "$AFD_DG_ROOT/offline.log")
        test -d "$DG_JIT_CACHE_DIR"
        export PYTHONPATH="$AFD_DG_ROOT:$runner:$root:$env_path"
    fi
    echo "START $variant $cp $(date -Is)"
    python3 -m torch.distributed.run --standalone --nproc-per-node="$ranks" --module measure_nova_return "$run" "$variant" "$cp" "${@:3}" 2>&1 | tee "$variant-$cp.log"
    python3 -B -m zipfile -c raw.zip ./*.json
    echo "ARCHIVE $(sha256sum raw.zip)"
}
run_return_case oracle 1 "$@"
for cp in 1 2 4;do
    run_return_case four "$cp" "$@"
    run_return_case nova "$cp" "$@"
done
echo "RETURN_CMP_OK $run"
