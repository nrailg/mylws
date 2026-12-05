#!/usr/bin/env bash
set -euo pipefail

example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cuda_dir=${CUDA_HOME:-/usr/local/cuda}
build_dir=$(mktemp -d)
trap 'rm -f "$build_dir/all_gather"; rmdir "$build_dir"' EXIT

mpicxx -O2 -DOMPI_SKIP_MPICXX -I"$cuda_dir/include" "$example_dir/main.cpp" \
  -L"$cuda_dir/lib64" -Wl,-rpath,"$cuda_dir/lib64" -lcudart -lnccl \
  -o "$build_dir/all_gather"

export NCCL_WIN_ENABLE=1
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
mpi=(mpirun -np 8 --oversubscribe --bind-to none --map-by slot)
if [[ $EUID -eq 0 ]]; then
  mpi+=(--allow-run-as-root)
fi

for window in 0 1 1 0 0 1; do
  timeout 45s "${mpi[@]}" "$build_dir/all_gather" "$window"
done
