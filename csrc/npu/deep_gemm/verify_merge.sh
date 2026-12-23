#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Run inside the VA035 image, with all eight NPUs available.
set -o pipefail
cd "$(dirname "$0")" || exit 1
source ./env.sh
set -eu
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONUNBUFFERED=1
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
dg=$(readlink -f build/va035-current)
test -s "$dg/offline.log" || { echo "Run afd_va035_offline.sh build first"; exit 1; }
run=$(mktemp -d "$PWD/build/verify-merge.XXXXXXXX")
echo "RUN_DIR=$run"
# The script directory also contains the standalone module. Pin the offline
# extension ahead of it, and keep native and split imports in separate processes.
export PYTHONPATH="$dg:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONSAFEPATH=1
export AFD_DG_ROOT="$dg"
cd "$run"
export DG_JIT_CACHE_DIR="$run/image_jit:/opt/deep-build-cache/dg_jit"
python3 -m torch.distributed.run --standalone --nproc-per-node=4 --module verify_merge native
DG_JIT_CACHE_DIR=$(sed -n 's/^OFFLINE_CACHE=//p' "$dg/offline.log")
test -d "$DG_JIT_CACHE_DIR"
python3 -m torch.distributed.run --standalone --nproc-per-node=8 --module verify_merge split
