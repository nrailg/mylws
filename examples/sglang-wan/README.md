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

## 单卡跑分

| Feature / 配置 | 做了什么 | 4 步（秒） | 4 步省下 | 40 步（秒） |
| --- | --- | ---: | ---: | ---: |
| Snapshot offload（`mylws`） | 保留 CPU 权重，按阶段上卡 | 71.81 → 27.88 | **43.93 秒** | — |
| `--pin-offload` | 用 pinned memory 加快权重 H2D | 27.88 → 20.56 | **7.32 秒** | — |
| `--token-major` | 让 DiT 的 token layout 连续 | 20.56 → 19.57 | **0.99 秒** | 175.38 → 165.88 |
| `--text-kv-cache` | 在单个请求内复用 cross-attention 的 text K/V | 19.597 → 19.419 | **0.18 秒** | — |
| `--conditioning-cache` | 跨请求复用相同 prompt 的编码 | 19.419 → 19.101 | **0.32 秒** | — |
| `--vae-channels-last` | 将 VAE 的 Conv3d 权重转成 `channels_last_3d` | 19.101 → 20.596 | **慢 1.50 秒** | — |
| `--fused-dit-ops` | 融合 LayerNorm、modulation、residual、Q/K RMSNorm 和 RoPE | 20.596 → 17.920 | **2.68 秒** | — |
| `--fused-linear-gelu` | 融合 FFN input projection 和 GELU | 17.920 → 16.174 | **1.75 秒** | — |
| `--dit-cudnn-sdpa` | 将 fused DiT 的 self-attention 从 Flash 切到 cuDNN | 16.174 → 16.078 | **0.10 秒** | — |
| `--dit-resident` | 在完整配置上让两套 DiT 常驻 | 16.08 → 15.02 | **1.06 秒** | — |
| Diffusers group offload（早期） | 在 token-major 配置上逐层预取 DiT | 19.57 → 21.85 | **慢 2.28 秒** | — |
| Diffusers baseline | Model CPU offload | 71.81 | — | — |
| **mylws 完整配置** | 下方复现命令 | **16.08** | — | **120.88** |
| SGLang `reference` | Component offload | 18.87 | — | 139.45 |
| SGLang `auto` | Layerwise offload | 16.37 | — | 138.75 |
| SGLang `resident` | DiT 常驻 + cuDNN | 16.98 | — | 144.98 |
| SGLang `resident-compile` | DiT 常驻 + regional DiT compile 和 VAE compile | 16.23 | — | 136.57 |
| SGLang `resident`（权重对照） | Torch SDPA，两套 DiT 常驻 | 15.06 | — | 144.15 |
| SGLang `layerwise-offload`（权重对照） | Torch SDPA，DiT 逐层预取 | 14.37 | 0.69 秒 | 136.97 |
| **mylws `--dit-layerwise-offload`** | 用 SGLang manager 替换 Diffusers group offload | **13.35** | **3.12 秒** | **117.59** |

Text K/V 到 cuDNN 是同一轮逐项累加，起点复测为 19.60 秒。常驻把峰值 reserved 显存从 28.40 GiB 增至 62.96 GiB。早期的 Diffusers group offload 把峰值 allocated 显存从 27.62 GiB 降至 10.88 GiB。Token-major 在 40 步对照里省了 9.50 秒。

`--dit-layerwise-offload` 使用 SGLang 1.0.0 的 manager。它按 block 和 dtype 打包权重，用独立 copy stream 预取 2 层，计算 stream 通过 CUDA event 等待当前 block。保持其余优化配置一致，单卡 4 步只替换 manager 从 16.51 秒降至 13.39 秒。 [权重打包](https://github.com/sgl-project/sglang/pull/16081) · [CUDA event 预取](https://github.com/sgl-project/sglang/pull/17693)

SGLang 权重对照用 launcher 的 GPU 0，mylws 逐层预取用同一台的 GPU 4。在 GPU 4 上复测，SGLang 逐层预取的 4 步中位数为 14.24 秒。GPU 6 上同步计时测得 SGLang 4 步去噪常驻为 14.47 秒，逐层预取为 13.76 秒，VAE 解码均约 0.50 秒。mylws 的 4 步和 40 步峰值 allocated 显存均为 11.85 GiB。 [SGLang 同步计时](https://github.com/sgl-project/sglang/pull/34124)

### 复现

单张 RTX PRO 5000 72 GB，832×480、17 帧、16 fps，seed 42。使用同一 Wan2.2-T2V-A14B-Diffusers checkpoint，BF16 DiT 和 text encoder、FP32 VAE、UniPC `flow_shift=12`、high/low-noise CFG `4.0/3.0`。默认 prompt 为 `A red tram moves through a quiet street at dusk.`，negative prompt 为空。

预热 1 次，跑 3 次取中位数，包含 MP4 导出。mylws 完整配置和 SGLang `resident-compile` 在正式采样复用 prompt 编码。使用 PyTorch 2.14.1+cu130、Diffusers 0.37.0、SGLang 1.0.0。Fusion 和 attention backend 会改变浮点舍入，视频均通过 `ffprobe` 校验。

```bash
source /opt/venvs/mylws-sglang-wan-100/bin/activate
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SGLANG_CACHE_DIT_ENABLED=false CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

model_path="${MY_DFS:?}/hf-hub/Wan-AI/Wan2.2-T2V-A14B-Diffusers"
steps=40 # 改成 4 复现短样本
common_args=(--model-path "$model_path" --output-dir "outputs/sglang-wan/${steps}-steps" \
  --width 832 --height 480 --num-frames 17 --num-inference-steps "$steps" --seed 42 --runs 3)

python examples/sglang-wan/benchmark.py mylws "${common_args[@]}" \
  --pin-offload --token-major --text-kv-cache --conditioning-cache --vae-channels-last \
  --fused-dit-ops --fused-linear-gelu --dit-cudnn-sdpa
python examples/sglang-wan/benchmark.py sglang "${common_args[@]}" --sglang-profile resident-compile
```

复现 mylws 逐层预取时，在上面的 mylws 命令里将 `--vae-channels-last` 换成 `--dit-layerwise-offload`。原生 SGLang 权重放置对照固定 Torch SDPA、conditioning cache、text encoder 和 VAE 的 snapshot offload，关闭 compile。Layerwise 使用 2 层预取，常驻 block 数为 0。对照脚本和日志在 `2026-12-07-layerwise-parity-215d157c/`。

原始日志在 `$MY_DFS/work/mylws/outputs/sglang-wan/` 下。权重与 SGLang 对照见 `2026-12-05-opt-8b2882c6/`，40 步完整配置见 `2026-12-06-layerwise-7a438e46/gelu.log`，逐项消融见 `2026-12-07-ablation-f5d9ede0/ablation.log`。
