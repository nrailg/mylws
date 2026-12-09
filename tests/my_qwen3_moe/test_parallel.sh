#!/usr/bin/env bash
set -euo pipefail

test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
checkpoint="$(cd -- "${1:?Pass a local Qwen3-30B-A3B checkpoint}" && pwd)"
shift
hostfile="$(mktemp)"
trap 'rm -f "$hostfile"' EXIT
awk 'NF && $1 !~ /^#/ { print $1 " slots=1"; if (++nodes == 2) exit }' /etc/mpi/hostfile > "$hostfile"

export PYTHONPATH="$test_dir/../../src${PYTHONPATH:+:$PYTHONPATH}"
export LIBRARY_PATH="${LIBRARY_PATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export MASTER_ADDR="${MASTER_ADDR:-${__HOST_IP__:?Set MASTER_ADDR to the launcher address}}"
export MASTER_PORT="${MASTER_PORT:-29500}" SEQ_LEN="${SEQ_LEN:-32}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond1}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export checkpoint test_dir

# 避免 Open MPI 启动子进程时遍历 launcher 的超大 fd 范围。
ulimit -Sn 65536
mpirun --allow-run-as-root -np 2 --bind-to none --map-by slot --hostfile "$hostfile" \
    --mca btl_tcp_if_include bond1 --mca oob_tcp_if_include bond1 --mca routed direct \
    -x PATH -x LIBRARY_PATH -x LD_LIBRARY_PATH -x PYTHONPATH \
    -x MASTER_ADDR -x MASTER_PORT -x NCCL_SOCKET_IFNAME -x PYTORCH_ALLOC_CONF \
    -x checkpoint -x test_dir -x SEQ_LEN \
    bash -c '
        exec torchrun --nnodes="$OMPI_COMM_WORLD_SIZE" --nproc-per-node=8 \
            --node-rank="$OMPI_COMM_WORLD_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
            "$test_dir/test_parallel.py" --checkpoint "$checkpoint" --seq-len "$SEQ_LEN" "$@"
    ' bash "$@"
