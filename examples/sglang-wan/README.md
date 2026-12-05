# Wan2.2-T2V-A14B

## Diffusers baseline

`diffusers_baseline.py` 在单张 CUDA GPU 上运行 Wan2.2-T2V-A14B，生成一段 832×480、17 帧、16 fps 的 MP4。去噪循环来自 Diffusers 0.37.0，使用 high-noise / low-noise BF16 DiT、CFG 和 FP32 VAE。模块通过 `enable_model_cpu_offload` 按执行顺序搬到 GPU。

在下文的 venv 中使用 Diffusers 0.37.0。若尚未安装 `accelerate`，在同一 venv 安装它以启用 component offload。从仓库根目录运行。

```bash
source /opt/venvs/mylws-sglang-wan-100/bin/activate
model_path="${MY_DFS:?}/hf-hub/Wan-AI/Wan2.2-T2V-A14B-Diffusers"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python examples/sglang-wan/diffusers_baseline.py \
  --model-path "$model_path" --output outputs/sglang-wan/wan22-diffusers.mp4

ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames \
  -of default=noprint_wrappers=1 outputs/sglang-wan/wan22-diffusers.mp4
```

本地用小型随机权重在 CPU 上核对了去噪循环。4 步分别调用 high-noise 和 low-noise DiT 各 4 次（含 CFG），解码后与 Diffusers `WanPipeline` 逐像素相同，并通过 H.264 MP4 校验。完整 A14B checkpoint 的 GPU 验证待补。

## SGLang

在单机 8 张 RTX PRO 5000 Blackwell 72 GB 上使用 `TP4 × CFG2`。两套 BF16 DiT 都驻留在 GPU 上，每张卡保存所在 TP group 的权重分片。Text encoder 使用 component offload。

### 创建 Python venv

需要 Linux、Python 3.12、支持 CUDA 13.0 的 NVIDIA driver，以及用来验证 MP4 的 `ffprobe`。
在新 worker 上用 `uv` 创建环境并安装 SGLang。

```bash
uv venv --python 3.12 /opt/venvs/mylws-sglang-wan-100
uv pip install --python /opt/venvs/mylws-sglang-wan-100/bin/python \
  --default-index https://pypi.org/simple/ \
  --prerelease allow 'sglang[diffusion]==1.0.0'
```

实测时，`uv venv` 的 `--python` 指向 worker 上已有的 Python 3.12.13 解释器 `/opt/venvs/mylws-qwen-sglang-fh0UjG/bin/python`。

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
