#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

cd "$(dirname "$0")" || exit 1
# shellcheck source=/dev/null
source ./env.sh || exit 1
set -euo pipefail
out=build/return-ccu
cmake -S aicpu -B "$out" -DCMAKE_PREFIX_PATH="$ASCEND_HOME_PATH" -DCMAKE_BUILD_TYPE=Release
cmake --build "$out" --verbose
python3 -B - "$out" <<'PY'
import ctypes
import torch, torch_npu
import sys
k=ctypes.CDLL(sys.argv[1]+'/libdg_shard_return.so')
assert k.DgOpenCcu and k.DgPost
assert k.DgLaunchShardReturn
assert not torch.npu.is_initialized()
print('RETURN_BUILD_OK')
PY
