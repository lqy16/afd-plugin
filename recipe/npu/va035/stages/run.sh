#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"/../../../..
original_pythonpath=${PYTHONPATH:-}
source ./csrc/npu/deep_gemm/env.sh
echo "PROBE $(date -Is) $ASCEND_AICPU_PATH"
export AFD_MAX_MBT=32768 AFD_MBT=32768 NATIVE_MBT=16384 AFD_DG_MERGE_LIMIT=1
export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_SOURCE_ORDER=interleaved AFD_DG_FFN_PROFILE=0
export AFD_INITIAL_GIB=12 AFD_MARGIN_GIB=4 MODEL_PATH=/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1
unset DP_INPUT_LENS DP_BATCH_SIZES
export AFD_RUN_ROOT=${STAGE_BASE:?} PYTHONDONTWRITEBYTECODE=1
t=$(mktemp -d /tmp/afd128-hcomm.XXXXXXXX)
trap 'rm -rf -- "$t"' EXIT
d="$t/$(basename "$ASCEND_HOME_PATH")"
python3 - "$ASCEND_AICPU_PATH" "$d" <<'PY'
from pathlib import Path
import sys,shutil,hashlib
p,q=map(Path,sys.argv[1:])
assert p.name=='cann-9.3.0.P253'
path=Path('opp/built-in/op_impl/aicpu/kernel')
cfg=Path('conf/ascend_package_load.ini')
name='aicpu_hcomm.tar.gz'
dest='aicpu_hcomm_p253.tar.gz'
for base,skip in ((Path(),['opp','conf','lib64','aarch64-linux']), (Path('conf'),[cfg.name]),(Path('opp'),['built-in']), (Path('opp/built-in'),['op_impl']), (Path('opp/built-in/op_impl'),['aicpu']), (Path('opp/built-in/op_impl/aicpu'),['kernel']), (path,[name])):
 (q/base).mkdir(parents=True,exist_ok=True)
 for f in (p/base).iterdir():
  if f.name not in skip: (q/base/f.name).symlink_to(f)
src=p/path/name; out=q/path/dest
shutil.copyfile(src,out)
assert src.read_bytes()==out.read_bytes()
text=(p/cfg).read_text()
assert text.count('name:'+name)==1
(q/cfg).write_text(text.replace('name:'+name,'name:'+dest))
for base in [Path('aarch64-linux'),Path('aarch64-linux/lib64')]:
 (q/base).mkdir(parents=True,exist_ok=True)
 for f in (p/base).iterdir():
  if base==Path('aarch64-linux') and f.name in ('opp','conf','lib64'): continue
  if f.name=='libtsdclient.so':
   shutil.copyfile(f,q/base/f.name)
   assert (q/base/f.name).read_bytes()==f.read_bytes()
  else:(q/base/f.name).symlink_to(f)
for x in ('opp','conf'): (q/'aarch64-linux'/x).symlink_to(q/x)
(q/'lib64').symlink_to(q/'aarch64-linux/lib64')
print("Original signed package" ,hashlib.sha256(out.read_bytes()).hexdigest())
PY
orig="$ASCEND_HOME_PATH"
export AFD_HCC_PACKAGE_PATH="$d"
function run_inside() {
export ASCEND_HOME_PATH="$orig" ASCEND_TOOLKIT_HOME="$orig" ASCEND_AICPU_PATH="$orig"
echo BEGIN "$1" "$(date -Is)" "$(git rev-parse HEAD)"
sed '/^export HF_HUB_OFFLINE/i export ASCEND_AICPU_PATH="$AFD_HCC_PACKAGE_PATH" ASCEND_OPP_PATH="$AFD_HCC_PACKAGE_PATH/opp" ASCEND_HOME_PATH="$AFD_HCC_PACKAGE_PATH" ASCEND_TOOLKIT_HOME="$AFD_HCC_PACKAGE_PATH" LD_LIBRARY_PATH="$AFD_HCC_PACKAGE_PATH/aarch64-linux/lib64:$LD_LIBRARY_PATH"' afd_va035_offline.sh | bash -c 'source /dev/stdin' "$PWD/afd_va035_offline.sh" "$1" inside
}
export ASCEND_HOME_PATH="$d" ASCEND_AICPU_PATH="$d" ASCEND_TOOLKIT_HOME="$d" ASCEND_OPP_PATH="$d/opp" LD_LIBRARY_PATH="$d/aarch64-linux/lib64:$LD_LIBRARY_PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_BATCH_INVARIANT=0
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OMP_PROC_BIND=false
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
export PYTHONPATH="$PWD/csrc/npu/deep_gemm:$PWD:$PWD/recipe/npu/va035:${PYTHONPATH:-}"
export DG_JIT_CACHE_DIR="$PWD/csrc/npu/deep_gemm/build/sync-cache"
export AFD_DG_SYNC_TIMING=1
export STAGE_RUN="$AFD_RUN_ROOT/sync"
mkdir -p "$STAGE_RUN"
here=recipe/npu/va035/stages
function launch_ep8() {
  local name=$1
  shift
  local log="$STAGE_RUN/$name.log"
  local port
  port=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
  echo BEGIN "$name" "$(date -Is)"
  if ! timeout --foreground -k 80s 3600s python3 -B -u -m torch.distributed.run --nnodes=1 --nproc-per-node=8 --master-addr=127.0.0.1 --master-port="$port" --max-restarts=0 "$@" 2>&1 | tee "$log" |awk '/KERNEL_MATCH|BENCH |Shared Engram registration (start|done) rank=0|NPU KV cache size/{print substr($0,1,275);fflush()}';then
    grep -m10 -E 'Error:|Traceback|\[ERROR\]|failed:|errcode:|undefined symbol|ERROR rank=' "$log" |cut -c1-340||:
    for e in "$STAGE_RUN"/error*.txt; do if [[ -f $e ]];then tail -28 "$e";break;fi;done
    sed -n '/\[rank[0-9]\]: Traceback/,+15p' "$log"|head -17|cut -c1-350 || :
    return 1
  fi
  echo DONE "$name" "$(date -Is)"
}
case "${1:-all}" in
    all|probe|sync|async) ;;
    *) exit 2;;
esac
rc=0
if [[ $1 == all || $1 == probe ]];then
  launch_ep8 probe "$here/probe.py" || rc=$?
fi
if [[ "$1" = sync || ( "$1" = all && "$rc" = 0 ) ]];then
  cp "$here/ep8/runs/checked.json" "$STAGE_RUN/"
  if launch_ep8 dataset "$here/ep8/worker.py" "$STAGE_RUN";then
    python3 -B "$here/ep8/report.py" "$STAGE_RUN" || rc=$?
    python3 -B recipe/npu/va035/sync_report.py "$STAGE_RUN" >"$STAGE_RUN/decode.log" && echo SYNC_CLOCK_OK || rc=$?
  else rc=1;fi
fi
if [[ $1 == all || $1 == async ]];then
  unset ASCEND_RT_VISIBLE_DEVICES AFD_DG_SYNC_TIMING DG_JIT_CACHE_DIR
  export PYTHONPATH="$original_pythonpath"
  export AFD_TIMING_DIR="$AFD_RUN_ROOT/timing"
  mkdir -p "$AFD_TIMING_DIR"
  export AFD_DG_FFN_PROFILE=0
  run_inside apc-bench || rc=$?
fi
echo "RESULT=$AFD_RUN_ROOT rc=$rc"
exit "$rc"
