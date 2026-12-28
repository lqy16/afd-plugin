#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
mode=${1:-check}
case "$mode" in
    check|bench) ;;
    *) echo "usage: bash run.sh check|bench"; exit 2 ;;
esac
set +e
source /usr/local/Ascend/ascend-toolkit/set_env.sh || exit 1
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh || exit 1
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 || exit 1
set -eo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_BATCH_INVARIANT=0
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OMP_PROC_BIND=false
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
python3 -m py_compile inputs.py report.py worker.py checks.py
python3 -B checks.py
echo 'COMPILE_AND_CHECK_OK'
if [[ "$mode" == check ]]; then exit 0; fi
if [[ -z ${ASCEND_RT_VISIBLE_DEVICES-unset} ]]; then echo "Requires the relay eight-card job"; exit 1; fi
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
out=$PWD/runs/${RELAY_JOB_ID:-$(date +%Y%m%d-%H%M%S)}
mkdir "$out"
echo "RUN_DIR=$out"
cp runs/checked.json "$out/"
git rev-parse HEAD > "$out/commit.txt"
sha256sum run.sh *.py > "$out/sources.sha256"
npu-smi info > "$out/npu_start.txt"
port=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
echo "START native DP8 EP8 force=1 engram=1 seqs=128 mbt=16384 depth=2 warm=4096 workload=16384"
set +e
timeout --foreground -k 90s 5400s python3 -B -u -m torch.distributed.run --nnodes=1 --nproc-per-node=8 \
    --master-addr=127.0.0.1 --master-port="$port" --max-restarts=0 worker.py "$out" 2>&1 |
    tee "$out/engine.log" | awk '/BENCH |Shared Engram registration (start|done) rank=0|Loading model weights took|GPU KV cache size|NPU KV cache size/ {print substr($0,1,480);fflush()}'
rc=${PIPESTATUS[0]}
set -e
npu-smi info > "$out/npu_end.txt" || true
if ((rc));then
    echo "WORKER_ERROR $rc"
    for e in "$out"/error*.txt; do if [[ -f $e ]]; then tail -38 "$e"; break; fi; done
    tail -25 "$out/engine.log"
    exit "$rc"
fi
python3 -B report.py "$out"
