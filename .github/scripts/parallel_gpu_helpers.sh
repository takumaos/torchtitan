#!/usr/bin/env bash
# Helper functions for running disjoint-GPU test commands concurrently on a
# multi-GPU runner with isolated caches and live prefixed log streaming.

PARALLEL_CACHE_DIR="${RUNNER_TEMP:-/tmp}/worker_caches"
mkdir -p "$PARALLEL_CACHE_DIR"
PARALLEL_STATUS=0

run_gpu_worker() {
  local name="$1" gpus="$2"
  shift 2
  local cdir="$PARALLEL_CACHE_DIR/$name"
  mkdir -p "$cdir/vllm" "$cdir/flashinfer" "$cdir/inductor" "$cdir/triton"
  (
    set -o pipefail
    export CUDA_VISIBLE_DEVICES="$gpus"
    export VLLM_CACHE_ROOT="$cdir/vllm"
    export FLASHINFER_WORKSPACE_BASE="$cdir/flashinfer"
    export TORCHINDUCTOR_CACHE_DIR="$cdir/inductor"
    export TRITON_CACHE_DIR="$cdir/triton"
    export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:+${PYTEST_ADDOPTS} }-p no:cacheprovider"
    "$@" 2>&1 | awk -v p="[$name] " '{print p $0; fflush()}'
  )
}

wait_worker() {
  local name="$1" pid="$2" rc=0
  wait "$pid" || rc=$?
  echo "===== $name finished (rc=$rc) ====="
  if [ "$rc" -ne 0 ]; then
    PARALLEL_STATUS=1
  fi
}
