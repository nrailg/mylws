# Wan2.2-T2V-A14B

## Diffusers baseline

`diffusers_baseline.py` 在单张 CUDA GPU 上运行 Wan2.2-T2V-A14B，生成一段 832×480、17 帧、16 fps 的 MP4。去噪循环来自 Diffusers 0.37.0，使用 high-noise / low-noise BF16 DiT、CFG 和 FP32 VAE。模块通过 `enable_model_cpu_offload` 按执行顺序搬到 GPU。

在下文的 venv 中使用 Diffusers 0.37.0 和 `accelerate`。从仓库根目录运行。

```bash
source /opt/venvs/mylws-sglang-wan-100/bin/activate
model_path="${MY_DFS:?}/hf-hub/Wan-AI/Wan2.2-T2V-A14B-Diffusers"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python examples/sglang-wan/diffusers_baseline.py \
  --model-path "$model_path" --output outputs/sglang-wan/wan22-diffusers.mp4

ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames \
  -of default=noprint_wrappers=1 outputs/sglang-wan/wan22-diffusers.mp4
```

本地用小型随机权重在 CPU 上核对了去噪循环。4 步分别调用 high-noise 和 low-noise DiT 各 4 次（含 CFG），解码后与 Diffusers `WanPipeline` 逐像素相同。完整 A14B checkpoint 在 Gemini launcher 单张 RTX PRO 5000 72 GB 上也通过了 H.264 MP4 校验。

## SGLang

在单机 8 张 RTX PRO 5000 Blackwell 72 GB 上使用 `TP4 × CFG2`。两套 BF16 DiT 都驻留在 GPU 上，每张卡保存所在 TP group 的权重分片。Text encoder 使用 component offload。

### 创建 Python venv

需要 Linux、Python 3.12、支持 CUDA 13.0 的 NVIDIA driver，以及用来验证 MP4 的 `ffprobe`。
用 `uv` 创建环境，安装 SGLang 和 Diffusers component offload 所需的 `accelerate`。

```bash
uv venv --python 3.12 /opt/venvs/mylws-sglang-wan-100
uv pip install --python /opt/venvs/mylws-sglang-wan-100/bin/python \
  --default-index https://pypi.org/simple/ \
  --prerelease allow 'sglang[diffusion]==1.0.0' 'accelerate==1.16.0'
```

Gemini launcher 已提供 Python 3.12 时，可以把 `uv venv` 的 `--python` 指向 `/opt/venvs/qwen-image-sglang-0523/bin/python`。

### 启动

将 `MY_DFS` 设置为当前 worker 上的个人 DFS 目录。权重目录使用完整的 Diffusers checkpoint，含 `transformer` 和 `transformer_2`。[Wan2.2-T2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers)

```bash
source /opt/venvs/mylws-sglang-wan-100/bin/activate
model_path="${MY_DFS:?}/hf-hub/Wan-AI/Wan2.2-T2V-A14B-Diffusers"
output_dir="${WAN_OUTPUT_DIR:-$PWD/outputs/sglang-wan}"
mkdir -p "$output_dir"
test -f "$model_path/model_index.json"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
sglang serve \
  --model-path "$model_path" --backend sglang \
  --num-gpus 8 --tp-size 4 --sp-degree 1 --cfg-parallel-size 2 \
  --performance-mode manual --use-fsdp-inference false \
  --component-residency dit=resident text_encoder=component-offload vae=resident \
  --enable-torch-compile false --warmup-mode off \
  --host 127.0.0.1 --port 31800 --output-path "$output_dir"
```

### 发送测试请求

服务就绪后，在同一 worker 的另一个终端运行。4 个去噪步骤能经过 high-noise 和 low-noise 两套 DiT，适合验证执行路径。

```bash
base_url=http://127.0.0.1:31800
curl -fsS "$base_url/health"

video_id="$(
  curl -fsS "$base_url/v1/videos" -H 'Content-Type: application/json' \
    -d '{"prompt":"A red tram moves through a quiet street at dusk.","size":"832x480","num_frames":17,"fps":16,"num_inference_steps":4,"seed":42}' \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])'
)"
while true; do
  job="$(curl -fsS "$base_url/v1/videos/$video_id")"
  status="$(printf '%s' "$job" | python3 -c 'import json, sys; print(json.load(sys.stdin)["status"])')"
  case "$status" in
    completed) break ;;
    failed|cancelled) printf '%s\n' "$job" >&2; exit 1 ;;
  esac
  sleep 2
done

curl -fsS "$base_url/v1/videos/$video_id/content" -o wan22-smoke.mp4
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames \
  -of default=noprint_wrappers=1 wan22-smoke.mp4
```

测试 720p 时，将请求中的 `size` 改为 `1280x720`，`num_frames` 改为 `81`，`num_inference_steps` 改为 `40`，并将输出文件名改为 `wan22-720p.mp4`。

### 实测

2026-12-03 在单机 8 张 RTX PRO 5000 Blackwell 72 GB（PCIe）上用 SGLang 1.0.0、PyTorch 2.14.1+cu130 和 NVIDIA driver 580.105.08 完成。服务从启动到就绪约 8 分 46 秒。每套 BF16 DiT 在每卡占约 6.66 GiB，两套 DiT 都加载后，服务空闲时单卡显存最高为 15.8 GiB。

| 分辨率 | 帧数 | 去噪步数 | 端到端耗时 | 单卡显存采样峰值 |
| --- | ---: | ---: | ---: | ---: |
| 832×480 | 17 | 4 | 57.05 秒 | 28.5 GiB |
| 1280×720 | 81 | 40 | 568.32 秒 | 25.7 GiB |

两次请求使用同一 prompt 依次执行，`ffprobe` 均确认输出为 16 fps 的 H.264 MP4。耗时包括提交、轮询、下载和媒体校验，首个请求包含 FlashInfer kernel JIT。显存通过 `nvidia-smi` 约每 2 秒采样，取 8 卡中的最高值。

视频和日志位于 `$MY_DFS/work/mylws/outputs/sglang-wan/2026-12-03-tp4-cfg2-962d7cb8/`。

## 速度对照

依次运行两个 backend，单卡对照使用同一张 GPU、同一 DFS checkpoint、BF16 DiT 和 text encoder、FP32 VAE。两边使用相同的 prompt、尺寸、帧数、步数、seed、CFG 和 `flow_shift=12`。两个 UniPC 实现的 sigma 序列略有差异，但 high-noise 和 low-noise DiT 的步数相同，4 步为 3+1，40 步为 26+14。单卡均使用 component offload，SGLang 的 8 卡配置单独报告。

`benchmark.py` 先预热 1 次，再跑 3 次取中位数。每次从提交生成到 MP4 写完计时，模型加载单列。两边都使用 x264 `medium` preset，计时结束后用 `ffprobe` 核对实际 MP4 的编码、分辨率、帧数和帧率。SGLang 关闭跨请求 conditioning cache。默认小样本为 832×480、17 帧、4 步，完整尺寸可给两边都追加 `--width 1280 --height 720 --num-frames 81 --num-inference-steps 40`。

```bash
source /opt/venvs/mylws-sglang-wan-100/bin/activate
model_path="${MY_DFS:?}/hf-hub/Wan-AI/Wan2.2-T2V-A14B-Diffusers"
mkdir -p outputs
run_dir="$(mktemp -d "$PWD/outputs/sglang-wan-compare.XXXXXX")"
common_args=(--model-path "$model_path" --output-dir "$run_dir")
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SGLANG_CACHE_DIT_ENABLED=false

CUDA_VISIBLE_DEVICES=0 python examples/sglang-wan/benchmark.py diffusers "${common_args[@]}"
CUDA_VISIBLE_DEVICES=0 python examples/sglang-wan/benchmark.py sglang "${common_args[@]}"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python examples/sglang-wan/benchmark.py sglang \
  --gpus 8 "${common_args[@]}"
```

### Gemini launcher 实测

2026-12-05 在单台 Gemini launcher 上运行，GPU 为 RTX PRO 5000 Blackwell 72 GB。使用 PyTorch 2.14.1+cu130、Diffusers 0.37.0、SGLang 1.0.0 和 Torch SDPA，直接从 DFS 读取同一份模型权重。

| Backend | GPU | 加载（秒） | 预热（秒） | 3 次生成（秒） | 中位数（秒） |
| --- | ---: | ---: | ---: | --- | ---: |
| Diffusers | 1 | 229.95 | 218.78 | 71.81, 71.92, 71.30 | 71.81 |
| SGLang | 1 | 234.71 | 95.36 | 18.88, 18.87, 18.81 | 18.87 |
| SGLang (`TP4 × CFG2`) | 8 | 525.11 | 13.71 | 6.66, 6.62, 6.62 | 6.62 |

生成规格为 832×480、17 帧、4 个去噪步骤，12 个 MP4 均通过校验。SGLang 单卡的生成用时是 Diffusers 的 26.3%。加载时间按表中顺序测量，受到 DFS 读缓存影响。视频、`benchmark.log` 和 `environment.log` 位于 `$MY_DFS/work/mylws/outputs/sglang-wan/2026-12-05-launcher-90cdc68b/`。

### mylws 单卡 weight placement

`mylws` backend 使用 snapshot offload。CPU 保留原始权重的 storage，text encoder、当前 DiT 和 VAE 分阶段上卡。阶段结束时释放 GPU 权重并恢复 CPU storage，GPU 上的 live buffers 正常搬回 CPU。[SGLang snapshot offload](https://github.com/sgl-project/sglang/pull/38535)

`--pin-offload` 在加载时把 offloaded weights 放入 pinned memory，完整模型的权重约占 64 GiB pinned host RAM。加 `--dit-resident` 时，两套 DiT 都驻留在 GPU，只有 text encoder 和 VAE 使用 snapshot offload。

`--token-major` 把 `patch_embedding` 的输出整理成 `channels_last_3d`，使后续 block 收到连续的 `[B, S, D]`，减少 LayerNorm 前的 layout copy。

```bash
CUDA_VISIBLE_DEVICES=0 python examples/sglang-wan/benchmark.py mylws \
  "${common_args[@]}" --pin-offload --token-major
CUDA_VISIBLE_DEVICES=0 python examples/sglang-wan/benchmark.py mylws \
  "${common_args[@]}" --pin-offload --dit-resident
```

同一张 RTX PRO 5000 72 GB 上，使用上表的 832×480、17 帧、4 步配置。

| mylws 配置 | 生成中位数（秒） | 峰值 allocated 显存（GiB） |
| --- | ---: | ---: |
| Snapshot offload | 27.88 | 27.62 |
| Pinned snapshot offload | 20.56 | 27.62 |
| Pinned snapshot offload + token-major layout | 19.57 | 27.62 |
| 两套 DiT 常驻，text encoder 和 VAE 使用 pinned snapshot | 19.36 | 64.35 |

同卡的原始 Diffusers 为 71.81 秒，SGLang component offload 为 18.87 秒。原始 Diffusers 的一次 75.33 秒 trace 中，两套 DiT 权重的 D2H 共约 34.74 秒，所有组件的 H2D 共约 7.04 秒。三组 mylws 各取一个 MP4，解码后均与原始 Diffusers 逐像素一致。

Token-major layout 的编码前 RGB 帧与原布局逐像素一致。

两套 DiT 常驻时，峰值 reserved 显存为 70.42 GiB，预热出现一次 allocator 分配告警，预热和三次正式生成均完成。Trace 和视频位于 `$MY_DFS/work/mylws/outputs/sglang-wan/2026-12-05-opt-8b2882c6/`。

同尺寸的 40 步对照在 `mylws --pin-offload` 和 `sglang` 两组命令都加上 `--num-inference-steps 40`。两边均在单卡上分阶段搬运组件，high-noise 和 low-noise DiT 分别运行 26 步和 14 步。

| 40 步单卡配置 | 三次生成（秒） | 中位数（秒） |
| --- | ---: | ---: |
| mylws pinned snapshot offload | 175.37, 175.38, 175.39 | 175.38 |
| mylws pinned snapshot offload + token-major layout | 165.97, 165.79, 165.88 | 165.88 |
| SGLang component offload | 139.46, 139.45, 139.40 | 139.45 |

mylws 的两组峰值 allocated 显存为 27.62–27.63 GiB，12 个 MP4 均通过校验。两组 mylws 各取一个 MP4，解码后逐像素一致。4 步和 40 步原始计时见同一目录下的 `pinned-residency.log` 和 `compute-ablation.log`。

### SGLang 原生配置对照

本例使用 SGLang v1.0.0。在 RTX PRO 5000 72 GB 上，Wan2.2 A14B 的 `auto` 配置为两套 DiT 启用 layerwise offload，DiT 的 prefetch window 为 2。计算当前层时用独立 CUDA stream 搬入即将使用的层，完成后释放对应的 GPU 权重。[Wan 部署配置](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/multimodal_gen/configs/pipeline_configs/wan.py#L308-L324) · [Layerwise offload 实现](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/multimodal_gen/runtime/managers/memory_managers/layerwise_offload.py#L996-L1008)

| `--sglang-profile` | DiT 权重 | DiT attention | 跨请求 conditioning cache |
| --- | --- | --- | --- |
| `reference` | Component offload | Torch SDPA | 关闭 |
| `auto` | 默认 layerwise offload | Torch SDPA | 开启 |
| `resident` | 两套 DiT 常驻，text encoder 和 VAE 使用 snapshot offload | cuDNN SDPA | 开启 |
| `resident-compile` | 与 `resident` 相同，并启用 DiT regional compile 和 VAE compile | cuDNN SDPA | 开启 |

三组使用 `quality=lossless`、BF16 DiT 和 FP32 VAE。默认会按适用条件使用 packed QKV、Wan VAE 的 `channels_last_3d` 和其他 native fusion。Conditioning cache 在同一 prompt 再次请求时复用编码。FP8、稀疏 attention、Cache-DiT 和 CFG Gate 会改变计算，属于另一类对照。[SGLang 优化与 quality 配置](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/sglang-diffusion/performance-optimization.mdx)

```bash
CUDA_VISIBLE_DEVICES=0 python examples/sglang-wan/benchmark.py sglang \
  --model-path "$model_path" --output-dir "$run_dir/4-steps" --sglang-profile auto
CUDA_VISIBLE_DEVICES=0 python examples/sglang-wan/benchmark.py sglang \
  --model-path "$model_path" --output-dir "$run_dir/4-steps" --sglang-profile resident
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
  python examples/sglang-wan/benchmark.py sglang \
  --model-path "$model_path" --output-dir "$run_dir/4-steps" --sglang-profile resident-compile
```

40 步对照把输出目录改为 `"$run_dir/40-steps"` 并加上 `--num-inference-steps 40`。

| SGLang 单卡配置 | 4 步中位数（秒） | 40 步中位数（秒） | 正式样本峰值 reserved 显存（GiB） |
| --- | ---: | ---: | ---: |
| `reference` | 18.87 | 139.45 | 41.92 |
| `auto` | 16.37 | 138.75 | 15.23 |
| `resident` | 16.98 | 144.98 | 69.26 |
| `resident-compile` | 16.23 | 136.57 | 69.87 |

这组单卡 workload 优先用 `auto`。`resident-compile` 对 4 步和 40 步分别省 0.13 秒和 2.18 秒，正式样本的 reserved 显存增加约 54.64 GiB。该编译配置在 72 GB 卡上使用 `expandable_segments`，4 步预热耗时 68.49 秒。

7,800 token、head dim 128 的 BF16 self-attention 单算子微测中，Torch SDPA 为 5.78 ms，cuDNN SDPA 为 5.20 ms。完整生成以表中数据为准。Dynamic batching 和 async output save 面向有多个请求排队的 serving，breakable CUDA graph 与 regional compile 使用不同执行路径。[SGLang 性能配置](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/sglang-diffusion/performance-optimization.mdx)

本次配置对照的 24 个 MP4 均通过校验。配置解析、attention 微测、原始计时和视频位于 `$MY_DFS/work/mylws/outputs/sglang-wan/2026-12-05-opt-8b2882c6/sglang-config/`。
