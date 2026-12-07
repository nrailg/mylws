# mylws

Lightweight implementations and examples for personal learning.

## Lightweight Implementations

- [my_chunked_ep](src/my_chunked_ep/README.md) provides standalone Chunked EP schedulers for PyTorch all-to-all and DeepEP.
- [my_fsdp](src/README.md#my_fsdp) implements per-parameter full sharding and gradient reduce-scatter in PyTorch.
- [myfa](src/README.md#myfa): TileLang Flash Attention with fixed-length and variable-length implementations.
- [my_fp8_quant](src/README.md#my_fp8_quant): 128×128 block-wise FP8 quantization in TileLang.

## Examples

- [AllGather + GEMM](examples/ag_gemm/README.md) pipelines NCCL AllGather with GEMM and shows how to measure SM contention.
- [AllGather context parallelism](examples/context_parallel_all_gather/README.md) overlaps KV head-group communication with BSHD FlashAttention-3/4 forward and compares serial, async, and full Gather execution.
- [NCCL window registration](examples/nccl-wnd-reg/README.md) demonstrates symmetric windows and measures AllGather latency in C++.
- [NCCL Simple LSA Kernel](examples/nccl-simple-lsa/README.md) verifies a device-side in-place AllReduce over PCIe P2P.
- [NCCL Pure GIN AlltoAll](examples/nccl-gin-alltoall/README.md) compares device-initiated network AlltoAll with `ncclAlltoAll`.
- [CUDA Graph with autograd](examples/cuda_graph_autograd/README.md) captures a single function inside an eager training loop.
- [Stream + Event sliding-window prefetch](examples/stream_event_prefetch/README.md) overlaps pinned H2D weight transfers with GPU compute using a fixed ring buffer and `CUDAEvent` backpressure.
- [CuTe C++ basics](examples/cute/README.md) covers Layout, Tensor, slicing, tiling, thread partition, layout algebra, CUDA SGEMM, and Hopper WGMMA with TMA.
- [Ray + NIXL communication](examples/ray_nixl/README.md): Transfer GPU tensors between two actors using `ray.put` / `ray.get`.
- [TQ as KV](examples/tq/README.md): Read and write tensors by sample key and field name.
- [Mooncake quickstart](examples/mooncake/README.md): Master setup, Store KV reads and writes, and memory transfers with Transfer Engine.
- [TensorDict quickstart](examples/tq/README.md#tensordict-quickstart): Batch indexing, field operations, and batch transformations.
- [Langfuse quickstart](examples/langfuse/README.md): Trace a recursive tree of questions and generated answers.
- [Voice questions about an image](examples/vision_voice/README.md) connects Whisper, Qwen3-VL, and Qwen3-TTS through Gradio.
- [Wan2.2-T2V-A14B](examples/sglang-wan/README.md) generates MP4 with a minimal Diffusers pipeline and serves the same checkpoint with SGLang.
- [vLLM-Omni Wan2.2 serving](examples/vllm-omni-wan-serve/README.md) sends video requests through a round-robin router to independent Wan2.2 servers.
