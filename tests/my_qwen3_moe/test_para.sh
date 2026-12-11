#!/usr/bin/env bash
set -euo pipefail

test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
checkpoint="$(cd -- "${1:?Pass a local Qwen3-30B-A3B checkpoint}" && pwd)"
shift
hostfile="$(mktemp)"

unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$test_dir/../../src:$test_dir${PYTHONPATH:+:$PYTHONPATH}"
export LIBRARY_PATH="${LIBRARY_PATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export RAY_HEAD_IP="${RAY_HEAD_IP:-${MASTER_ADDR:-${__HOST_IP__:?Set RAY_HEAD_IP or MASTER_ADDR}}}"
export RAY_PORT="${RAY_PORT:-6379}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond1}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-0}"
export PYTHONUNBUFFERED=1

head -n 2 /etc/mpi/hostfile | sed 's/slots=8/slots=1/g' > "$hostfile"

# 避免 Open MPI 启动子进程时遍历 launcher 的超大 fd 范围。
ulimit -Sn 65536

mpi_run() {
    mpirun --allow-run-as-root -np 2 --bind-to none --map-by slot --hostfile "$hostfile" \
        --mca btl_tcp_if_include bond1 --mca oob_tcp_if_include bond1 --mca routed direct \
        -x PATH -x LIBRARY_PATH -x LD_LIBRARY_PATH -x PYTHONPATH \
        -x RAY_HEAD_IP -x RAY_PORT \
        -x NCCL_SOCKET_IFNAME -x PYTORCH_ALLOC_CONF \
        -x RAY_DEDUP_LOGS -x PYTHONUNBUFFERED \
        "$@"
}

stop_ray() {
    mpi_run bash -c 'ray stop -f >/dev/null 2>&1 || true' || true
}

cleanup() {
    stop_ray
    rm -f "$hostfile"
}
trap cleanup EXIT

stop_ray
mpi_run bash -c '
    unset CUDA_VISIBLE_DEVICES
    if [[ "$OMPI_COMM_WORLD_RANK" == "0" ]]; then
        ray start --head --node-ip-address="$RAY_HEAD_IP" --port="$RAY_PORT"
    else
        for _ in $(seq 1 15); do
            ray start --address="${RAY_HEAD_IP}:${RAY_PORT}" && exit 0
            sleep 1
        done
        exit 1
    fi
'

export RAY_ADDRESS="${RAY_HEAD_IP}:${RAY_PORT}"
python3 -m pytest -s "$test_dir/test_para.py::test_qwen3_moe_para" \
    --checkpoint "$checkpoint" \
    --master-port "$MASTER_PORT" \
    "$@"
