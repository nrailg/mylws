# mylws

Lightweight implementations and examples for personal learning.

## Lightweight Implementations

- [myfa](src/README.md#myfa): TileLang Flash Attention with fixed-length and variable-length implementations.
- [my_fp8_quant](src/README.md#my_fp8_quant): 128×128 block-wise FP8 quantization in TileLang.

## Examples

- [Elastic SFT with TorchFT](examples/sft_trainer_ft/README.md) trains Qwen2.5-Math with FSDP2, drops and rejoins a replica from an external launcher, and checks loss and gradients against a single replica.
- [AllGather + GEMM](examples/ag_gemm/README.md) pipelines NCCL AllGather with GEMM and shows how to measure SM contention.
- [AllGather context parallelism](examples/context_parallel_all_gather/README.md) overlaps KV head-group communication with BSHD FlashAttention-3/4 forward and compares serial, async, and full Gather execution.
- [NCCL window registration](examples/nccl-wnd-reg/README.md) demonstrates symmetric windows and measures AllGather latency in C++.
- [NCCL Simple LSA Kernel](examples/nccl-simple-lsa/README.md) verifies a device-side in-place AllReduce over PCIe P2P.
- [NCCL Pure GIN AlltoAll](examples/nccl-gin-alltoall/README.md) compares device-initiated network AlltoAll with `ncclAlltoAll`.
- [Qwen3 MoE Ulysses attention](examples/my_qwen3_moe/README.md) compares NCCL and Copy Engine exchange for full and sliding-window GQA on two GPUs.
- [myfa varlen](examples/myfa/README.md) tunes TileLang attention on a single H20 and compares forward and backward with FA3 on long and packed sequences.
- [Copy Engine all-to-all](examples/bench_ce/README.md) compares manual CUDA peer copies, default NCCL, and NCCL Zero-CTA on 2, 4, and 8 GPUs.
- [CUDA Graph with autograd](examples/cuda_graph_autograd/README.md) captures a single function inside an eager training loop.
- [Stream + Event sliding-window prefetch](examples/stream_event_prefetch/README.md) overlaps pinned H2D weight transfers with GPU compute using a fixed ring buffer and `CUDAEvent` backpressure.
- [CuTe C++ basics](examples/cute/README.md) covers Layout, Tensor, slicing, tiling, thread partition, layout algebra, CUDA SGEMM, and Hopper WGMMA with TMA.
- [1D TMA double buffering](examples/tma/README.md) compares one and two shared memory buffers with adjustable FP32 compute.
- [Ray + NIXL communication](examples/ray_nixl/README.md): Transfer GPU tensors between two actors using `ray.put` / `ray.get`.
- [TQ as KV](examples/tq/README.md): Read and write tensors by sample key and field name.
- [Mooncake quickstart](examples/mooncake/README.md): Master setup, Store KV reads and writes, and memory transfers with Transfer Engine.
- [TensorDict quickstart](examples/tq/README.md#tensordict-quickstart): Batch indexing, field operations, and batch transformations.
- [Langfuse quickstart](examples/langfuse/README.md): Trace a recursive tree of questions and generated answers.
- [Voice questions about an image](examples/vision_voice/README.md) connects Whisper, Qwen3-VL, and Qwen3-TTS through Gradio.
- [Wan2.2-T2V-A14B](examples/sglang-wan/README.md) generates MP4 with a minimal Diffusers pipeline and serves the same checkpoint with SGLang.
- [vLLM-Omni Wan2.2 serving](examples/vllm-omni-wan-serve/README.md) sends video requests through a round-robin router to independent Wan2.2 servers.
