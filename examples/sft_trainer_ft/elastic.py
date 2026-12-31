"""一台机器一个 FSDP2 replica，TorchFT 只管理相同 rank 之间的通信。"""

import os
import socket
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist
import torchft
from torchft.checkpointing.http_transport import HTTPTransport

# 容器可以有相同的 hostname。TorchFT 的 TCPStore 和 HTTPTransport
# 各自发布地址，不会沿用 Manager(hostname=...)。
HOST = socket.gethostname()
NODE_IP = os.environ.get('NODE_IP', HOST)


class ReplicaNCCL(torchft.ProcessGroupNCCL):
    def get_reconfigure_handle(self) -> str:
        return super().get_reconfigure_handle().replace(f'"{HOST}:', f'"{NODE_IP}:')


class ReplicaHTTP(HTTPTransport):
    def address(self) -> str:
        return super().address().replace(f'//{HOST}:', f'//{NODE_IP}:')


@contextmanager
def replica_manager(model, optimizer, replica: int):
    """同一组内 rank 总是拥有相同布局的参数和 Adam shard。"""

    def snapshot():
        return {'model': model.state_dict(), 'optimizer': optimizer.state_dict()}

    def restore(state):
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step = manager.current_step()
        assert {int(s['step']) for s in optimizer.state.values()} == {step}
        if dist.get_rank() == 0:
            print(f'RESTORE replica={replica} adam_step={step}', flush=True)

    timeout = timedelta(seconds=120)
    pg = ReplicaNCCL(timeout=timedelta(seconds=20))
    manager = torchft.Manager(
        pg=pg,
        state_dict=snapshot,
        load_state_dict=restore,
        min_replica_size=1,
        replica_id=f'sft_{replica}',
        hostname=NODE_IP,
        checkpoint_transport=ReplicaHTTP(timeout=timeout, num_chunks=0),
        init_sync=False,  # 每个 replica 加载同一份预训练权重。
        use_async_quorum=False,  # 恢复完模型和 optimizer 后，再按当前 DP 划分 batch。
        timeout=timeout,
        quorum_timeout=timedelta(minutes=5),
        max_retries=3,
    )
    try:
        yield manager
    finally:
        manager.shutdown()
        pg.abort(errored=False)


def start_step(manager: torchft.Manager) -> int:
    """同步完成恢复，返回已提交步数，即下一批数据的下标。"""
    manager.start_quorum()
    step = manager.current_step()
    # 避免只恢复了部分 shard 就按不一致的 step 切分数据。
    status = torch.tensor([step, -step, int(manager.errored() is not None)], device='cuda')
    dist.all_reduce(status, op=dist.ReduceOp.MAX)
    highest, neg_lowest, failed = status.tolist()
    if failed or highest != -neg_lowest:
        raise RuntimeError(f'Incomplete replica recovery: {status.tolist()}, {manager.errored()}')
    return step
