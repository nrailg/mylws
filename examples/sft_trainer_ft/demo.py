"""外部故障注入器。每台机器只管理它自己启动的子进程。"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def wait_for(path: Path) -> None:
    deadline = time.monotonic() + 300
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(0.2)


def on_terminate(signum, frame):
    # MPI 终止 launcher 时同样走 finally，回收本机子进程。
    raise SystemExit(128 + signum)


def launch(args, trainer_args, *, inject=False) -> list[int]:
    """启动独立的 FSDP2 组，观察 rank 0 输出，不向 trainer 传递故障计划。"""
    n = args.nproc_per_node
    cmd = [sys.executable, '-u', str(Path(__file__).with_name('main.py'))]
    cmd += ['--replica', str(args.node_rank), *trainer_args]
    if inject and args.kill_at != 'begin':
        cmd.append('--trace')
    workers = []
    committed = []
    retried_full_dp = False
    shrunk = False
    try:
        for rank in range(n):
            env = dict(os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(n))
            worker = subprocess.Popen(
                cmd,
                env=env,
                text=True,
                stdout=subprocess.PIPE if rank == 0 else None,
            )
            workers.append(worker)
        print(f'LAUNCH node={args.node_rank} pids={[p.pid for p in workers]}', flush=True)
        for line in workers[0].stdout:
            print(line, end='', flush=True)
            if inject and len(committed) == 2 and line.startswith(args.kill_at.upper() + ' '):
                assert committed == [2 * n, 2 * n]
                print(f'KILL node=1 signal=SIGKILL {line.strip()}', flush=True)
                for worker in workers:
                    worker.kill()
                for worker in workers:
                    result = worker.wait()
                    assert result == -signal.SIGKILL, result
                return committed
            if not line.startswith(('COMMIT ', 'RETRY ')):
                continue
            fields = dict(part.split('=', 1) for part in line.split()[1:])
            dp = int(fields['dp'])
            step = int(fields['step'])
            if args.node_rank == 0:
                assert step == len(committed) + 1 and int(fields['pid']) == workers[0].pid
                first = (step - 1) * args.gbs
                assert fields['samples'] == f'[{first},{first + args.gbs})'
            if line.startswith('RETRY '):
                retried_full_dp |= dp == 2 * n
                continue
            if args.node_rank == 0:
                if step == 1:
                    (args.run_dir / 'ready').touch()
                if dp == n and committed and committed[-1] == 2 * n:
                    # 投票后掉线，固定组可能已提交本步。否则应在缩容时重放。
                    if args.kill_at == 'voted' and committed.count(2 * n) == 3:
                        print(f'SURVIVED step={step - 1} dp={2 * n}', flush=True)
                    else:
                        assert committed.count(2 * n) == 2 and retried_full_dp
                    shrunk = True
                    (args.run_dir / 'shrunk').touch()
            retried_full_dp = False
            committed.append(dp)
        for worker in workers:
            if worker.wait() != 0:
                raise RuntimeError(f'worker {worker.pid} exited with {worker.returncode}')
        assert not inject, 'Run ended before fault injection. Increase --steps.'
        if args.node_rank == 0:
            assert shrunk and len(committed) == args.steps
        return committed
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
        for worker in workers:
            worker.wait()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='传给 main.py 的参数包括 --model 模型目录 --data JSONL目录 [--seq-len 4096] '
        '[--check | --check-steps 10 20 | --perf --warmup 10]。',
    )
    parser.add_argument('--node-rank', type=int, choices=[0, 1], required=True)
    parser.add_argument('--nproc-per-node', type=int, default=8)
    parser.add_argument('--run-dir', type=Path, required=True, help='两台机器共享的全新目录')
    parser.add_argument('--leader', required=True, help='固定节点的可达 IP')
    parser.add_argument('--port', type=int, default=29510)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--gbs', type=int, default=32)
    parser.add_argument(
        '--kill-at',
        choices=['begin', 'micro', 'voted'],
        default='begin',
        help='在 step 开始、首轮 backward 完成或超卖组投票通过后发送 SIGKILL',
    )
    args, trainer_args = parser.parse_known_args()
    trainer_args.extend(['--steps', str(args.steps), '--gbs', str(args.gbs)])
    n = args.nproc_per_node
    assert n > 0
    if args.kill_at == 'micro' and args.gbs <= 2 * n:
        parser.error('--kill-at micro needs at least two microbatches per rank at full DP')
    signal.signal(signal.SIGTERM, on_terminate)
    os.environ.update(
        MASTER_ADDR='127.0.0.1',
        MASTER_PORT=str(args.port + 1),
        TORCHFT_LIGHTHOUSE=f'http://{args.leader}:{args.port}',
        TORCH_NCCL_NONBLOCKING_TIMEOUT='180',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',
    )
    if args.node_rank == 1:
        wait_for(args.run_dir / 'ready')
        launch(args, trainer_args, inject=True)
        wait_for(args.run_dir / 'shrunk')
        print('RESTART node=1', flush=True)
        history = launch(args, trainer_args)
        assert 2 * n in history, 'The restarted replica did not rejoin. Increase --steps.'
        (args.run_dir / 'rejoined').touch()
        return

    args.run_dir.mkdir(parents=True, exist_ok=False)
    lighthouse = subprocess.Popen(
        [
            'torchft_lighthouse',
            '--bind',
            f'0.0.0.0:{args.port}',
            '--min_replicas',
            '1',
            '--join_timeout_ms',
            '2000',
            '--quorum_tick_ms',
            '50',
        ]
    )
    try:
        history = launch(args, trainer_args)
        sizes = [dp for i, dp in enumerate(history) if i == 0 or dp != history[i - 1]]
        assert sizes == [n, 2 * n, n, 2 * n], f'{sizes=}. Increase --steps for a slow restart.'
        wait_for(args.run_dir / 'rejoined')
        print(f'PASS dp={sizes} commits={len(history)}', flush=True)
    finally:
        lighthouse.terminate()
        lighthouse.wait()


if __name__ == '__main__':
    main()
