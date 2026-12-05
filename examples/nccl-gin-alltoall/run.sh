#!/usr/bin/env bash
set -euo pipefail

example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cuda_dir=${CUDA_HOME:-/usr/local/cuda}
nccl_dir=${NCCL_HOME:?Set NCCL_HOME to the NCCL 2.32.3 SDK directory}
build_dir=$(mktemp -d)
trap 'if [[ -f "$build_dir/gin_alltoall" ]]; then unlink "$build_dir/gin_alltoall"; fi; rmdir "$build_dir"' EXIT

export LD_LIBRARY_PATH="$nccl_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$cuda_dir/bin/nvcc" -std=c++17 -O2 -arch=sm_90 -Xcompiler=-pthread \
  -I"$nccl_dir/include" "$example_dir/main.cu" -L"$nccl_dir/lib" -l:libnccl.so.2 \
  -o "$build_dir/gin_alltoall"
"$build_dir/gin_alltoall"
