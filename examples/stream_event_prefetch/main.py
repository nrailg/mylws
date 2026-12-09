import time
from collections.abc import Callable

import torch


@torch.no_grad()
def run_resident(x: torch.Tensor, gpu_weights: list[torch.Tensor]) -> torch.Tensor:
    for weight in gpu_weights:
        x = x @ weight
    torch.cuda.synchronize(x.device)
    return x


@torch.no_grad()
def run_serial_offload(x: torch.Tensor, cpu_weights: list[torch.Tensor]) -> torch.Tensor:
    device = x.device
    for weight_cpu in cpu_weights:
        weight_gpu = weight_cpu.to(device, non_blocking=False)
        x = x @ weight_gpu
        del weight_gpu
    torch.cuda.synchronize(device)
    return x


@torch.no_grad()
def run_diffusers_stream_sync(x: torch.Tensor, cpu_weights: list[torch.Tensor]) -> torch.Tensor:
    """对照 Diffusers group_offloading.py：mv_stream.synchronize() + 动态 .to() + record_stream。"""
    device = x.device
    num_layers = len(cpu_weights)
    compute_stream = torch.cuda.current_stream(device)
    mv_stream = torch.cuda.Stream(device=device)

    def onload(layer_idx: int) -> torch.Tensor:
        mv_stream.synchronize()
        with torch.cuda.stream(mv_stream):
            weight_gpu = cpu_weights[layer_idx].to(device, non_blocking=True)
            weight_gpu.record_stream(compute_stream)
        return weight_gpu

    cur_weight = onload(0)
    for i in range(num_layers):
        if i + 1 < num_layers:
            next_weight = onload(i + 1)
        else:
            mv_stream.synchronize()
            next_weight = None
        x = x @ cur_weight
        del cur_weight
        cur_weight = next_weight

    compute_stream.synchronize()
    return x


@torch.no_grad()
def run_event_ring_buffer(
    x: torch.Tensor,
    cpu_weights: list[torch.Tensor],
    window: int = 2,
) -> torch.Tensor:
    """固定槽位 ring buffer + 双 CUDAEvent（h2d_done / compute_done），循环内零 CPU 阻塞。"""
    device = x.device
    num_layers = len(cpu_weights)
    weight_shape = cpu_weights[0].shape
    dtype = cpu_weights[0].dtype

    compute_stream = torch.cuda.current_stream(device)
    mv_stream = torch.cuda.Stream(device=device)

    # 预分配 window 个固定 GPU buffer，把权重显存上限严格锁死在 window 层
    gpu_slots = [torch.empty(weight_shape, dtype=dtype, device=device) for _ in range(window)]
    h2d_done = [torch.cuda.Event() for _ in range(window)]
    compute_done = [torch.cuda.Event() for _ in range(window)]

    def prefetch(layer_idx: int) -> None:
        if layer_idx >= num_layers:
            return
        slot = layer_idx % window
        with torch.cuda.stream(mv_stream):
            # 复用槽位前，在 GPU 侧等待 compute_stream 用完该槽位的旧权重（不阻塞 CPU）。
            # 若不复用固定 buffer 而是动态 .to(device) 分配，此处改为 compute_done[slot].synchronize() 做 CPU 背压。
            if layer_idx >= window:
                mv_stream.wait_event(compute_done[slot])
            gpu_slots[slot].copy_(cpu_weights[layer_idx], non_blocking=True)
            h2d_done[slot].record(mv_stream)

    for i in range(min(window, num_layers)):
        prefetch(i)

    for i in range(num_layers):
        slot = i % window
        # GPU 侧等待本层 H2D 完成，不阻塞 CPU
        compute_stream.wait_event(h2d_done[slot])
        x = x @ gpu_slots[slot]
        # 标记本层计算完成，允许 mv_stream 复用该槽位预取第 i + window 层
        compute_done[slot].record(compute_stream)
        prefetch(i + window)

    compute_stream.synchronize()
    return x


def benchmark(
    name: str,
    fn: Callable[[], torch.Tensor],
    device: torch.device,
    ref_cpu: torch.Tensor | None = None,
    warmup: int = 2,
    runs: int = 5,
) -> tuple[torch.Tensor, float, float, float]:
    for _ in range(warmup):
        out = fn()
        del out

    times_ms: list[float] = []
    peak_alloc_mib = 0.0
    peak_resv_mib = 0.0
    out_cpu: torch.Tensor | None = None
    for _ in range(runs):
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000)
        peak_alloc_mib = max(peak_alloc_mib, torch.cuda.max_memory_allocated(device) / (1024**2))
        peak_resv_mib = max(peak_resv_mib, torch.cuda.max_memory_reserved(device) / (1024**2))
        out_cpu = out.cpu()
        del out

    assert out_cpu is not None
    if ref_cpu is not None:
        torch.testing.assert_close(out_cpu, ref_cpu)

    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    print(
        f'{name:26s} | median={median_ms:7.2f} ms | '
        f'peak_alloc={peak_alloc_mib:7.1f} MiB | peak_reserved={peak_resv_mib:7.1f} MiB'
    )
    return out_cpu, median_ms, peak_alloc_mib, peak_resv_mib


@torch.no_grad()
def run_case(
    label: str, num_layers: int, tokens: int, dim: int, window: int, device: torch.device
) -> None:
    print(f'\n=== {label} ===')
    torch.manual_seed(0)
    dtype = torch.bfloat16
    scale = dim**-0.5
    cpu_weights = [
        (torch.randn(dim, dim, dtype=dtype) * scale).pin_memory() for _ in range(num_layers)
    ]
    x0 = torch.randn(tokens, dim, dtype=dtype, device=device)

    total_mib = sum(w.numel() * w.element_size() for w in cpu_weights) / (1024**2)
    slot = torch.empty(dim, dim, dtype=dtype, device=device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for weight in cpu_weights:
        slot.copy_(weight, non_blocking=True)
    torch.cuda.synchronize(device)
    h2d_ms = (time.perf_counter() - t0) * 1000
    del slot
    print(
        f'Pure H2D ({total_mib:.0f} MiB): {h2d_ms:.2f} ms ({total_mib / 1024 / (h2d_ms / 1000):.1f} GiB/s)'
    )

    ref_cpu, t_serial, _, _ = benchmark(
        'serial_offload', lambda: run_serial_offload(x0, cpu_weights), device
    )
    _, t_diff, _, _ = benchmark(
        'diffusers_stream_sync',
        lambda: run_diffusers_stream_sync(x0, cpu_weights),
        device,
        ref_cpu=ref_cpu,
    )
    _, t_ring, _, _ = benchmark(
        f'event_ring_buffer (w={window})',
        lambda: run_event_ring_buffer(x0, cpu_weights, window=window),
        device,
        ref_cpu=ref_cpu,
    )

    gpu_weights = [w.to(device) for w in cpu_weights]
    benchmark(
        'resident (upper bound)',
        lambda: run_resident(x0, gpu_weights),
        device,
        ref_cpu=ref_cpu,
    )
    del gpu_weights, x0
    torch.cuda.empty_cache()

    print(
        f'Speedup vs serial: event_ring={t_serial / t_ring:.2f}x, '
        f'diffusers_sync={t_serial / t_diff:.2f}x | '
        f'event_ring vs diffusers_sync: {t_diff / t_ring:.2f}x'
    )


def main() -> None:
    assert torch.cuda.device_count() >= 1, 'This example requires one CUDA GPU'
    device = torch.device('cuda:0')
    print(f'GPU: {torch.cuda.get_device_name(device)}, PyTorch: {torch.__version__}')
    run_case(
        'Balanced (16x 128 MiB, T=4096)',
        num_layers=16,
        tokens=4096,
        dim=8192,
        window=2,
        device=device,
    )
    run_case(
        'Compute-heavy (16x 128 MiB, T=16384)',
        num_layers=16,
        tokens=16384,
        dim=8192,
        window=2,
        device=device,
    )


if __name__ == '__main__':
    main()
