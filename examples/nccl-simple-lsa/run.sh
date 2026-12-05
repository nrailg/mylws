#!/usr/bin/env bash
set -euo pipefail

example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cuda_dir=${CUDA_HOME:-/usr/local/cuda}
cuda_arch=${CUDA_ARCH:-sm_120}
build_dir=$(mktemp -d)
trap 'rm -f "$build_dir/simple_lsa"; rmdir "$build_dir"' EXIT

"$cuda_dir/bin/nvcc" -std=c++17 -O2 -arch="$cuda_arch" -Xcompiler=-pthread \
  "$example_dir/main.cu" -lnccl -o "$build_dir/simple_lsa"
"$build_dir/simple_lsa"
