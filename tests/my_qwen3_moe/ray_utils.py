"""Ray cluster helpers for multi-node GPU tests."""

import socket
import time

import ray
from ray.util.placement_group import PlacementGroup, placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy


@ray.remote(num_cpus=0, num_gpus=0)
def _get_node_ip() -> str:
    return ray.util.get_node_ip_address()


@ray.remote(num_gpus=1)
class _InfoActor:
    """发现每个 placement group bundle 所在的节点 IP 和 GPU ID。"""

    def get_ip_and_gpu_id(self) -> tuple[str, int]:
        return ray.util.get_node_ip_address(), int(ray.get_gpu_ids()[0])


def _bundle_sort_key(bundle_info: tuple[int, str, int]) -> tuple[list[int], int]:
    _, node_id, gpu_id = bundle_info
    try:
        ip_parts = [int(part) for part in node_id.split('.')]
    except ValueError:
        try:
            ip_parts = [int(part) for part in socket.gethostbyname(node_id).split('.')]
        except (OSError, TypeError):
            ip_parts = [ord(ch) for ch in node_id]
    return ip_parts, gpu_id


def get_bundle_node_ip(pg: PlacementGroup, bundle_index: int) -> str:
    """查询指定 placement group bundle 所在节点的 IP。"""
    return ray.get(
        _get_node_ip.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=bundle_index,
            )
        ).remote()
    )


def create_placement_group(num_gpus: int) -> tuple[PlacementGroup, list[int]]:
    """申请 Ray placement group，并按 (node_ip, gpu_id) 排序 bundle。"""
    bundles = [{'GPU': 1, 'CPU': 1} for _ in range(num_gpus)]
    pg = placement_group(bundles, strategy='PACK')
    ray.get(pg.ready())

    actors = [
        _InfoActor.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=i,
            )
        ).remote()
        for i in range(num_gpus)
    ]
    gpu_infos = ray.get([actor.get_ip_and_gpu_id.remote() for actor in actors])
    for actor in actors:
        ray.kill(actor)

    bundle_infos = [(i, gpu_infos[i][0], gpu_infos[i][1]) for i in range(num_gpus)]
    ordered = [info[0] for info in sorted(bundle_infos, key=_bundle_sort_key)]
    for rank, bundle_idx in enumerate(ordered):
        node_ip, gpu_id = gpu_infos[bundle_idx]
        print(
            f'  rank {rank:2d} -> bundle {bundle_idx:2d} (node={node_ip}, gpu={gpu_id})', flush=True
        )
    return pg, ordered


def wait_for_gpus(required_gpus: int, timeout_s: float = 30.0) -> int:
    """等待 Ray 集群注册到足够的 GPU 数量。"""
    deadline = time.monotonic() + timeout_s
    total_gpus = int(ray.cluster_resources().get('GPU', 0))
    while total_gpus < required_gpus and time.monotonic() < deadline:
        time.sleep(0.5)
        total_gpus = int(ray.cluster_resources().get('GPU', 0))
    return total_gpus
