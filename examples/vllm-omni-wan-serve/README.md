# vLLM-Omni Wan2.2 serving

客户端把 multipart 请求发到 router。Router 用 round robin 选择一个独立的 vLLM-Omni server，转发 `POST /v1/videos/sync`，再返回 server 的 MP4 和 `X-Upstream`。

## 运行

使用带 CUDA 的 vLLM-Omni 环境，环境内需有 `fastapi`、`httpx` 和 `uvicorn`。示例使用同一台机器上的两张 72 GB GPU 和本地 [Wan2.2-T2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) checkpoint。vLLM 及 CUDA 版本见 [vLLM-Omni 0.34.0 安装文档](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/docs/getting_started/installation/gpu/cuda.inc.md)。

每个 server 单独开一个 shell。第一个用 GPU 0 和端口 18091，第二个用 GPU 1 和端口 18092。

```bash
export WAN_MODEL=/path/to/Wan2.2-T2V-A14B-Diffusers
CUDA_VISIBLE_DEVICES=0 vllm serve "$WAN_MODEL" --omni \
  --host 127.0.0.1 --port 18091 --enforce-eager \
  --diffusion-offload-config '{"mode":"module","components":["dit","text_encoder"]}'
```

确认两个 server 的 `/health` 都返回 HTTP 200，再从仓库根目录启动 router。

```bash
python examples/vllm-omni-wan-serve/router.py \
  http://127.0.0.1:18091 http://127.0.0.1:18092
```

把两条请求都发给 router。两次响应的 `X-Upstream` 应依次为端口 18091 和 18092。使用 `ffprobe` 确认返回的 MP4 为 832×480、17 帧、16 fps。

```bash
for seed in 42 43; do
  curl --fail-with-body --silent --show-error \
    --dump-header "wan-${seed}.headers" --output "wan-${seed}.mp4" \
    -F 'prompt=A cat walks along a sunlit wooden fence.' \
    -F 'size=832x480' -F 'num_frames=17' -F 'fps=16' \
    -F 'num_inference_steps=4' -F "seed=${seed}" \
    http://127.0.0.1:18090/v1/videos/sync
  grep -i '^x-upstream:' "wan-${seed}.headers"
  ffprobe -v error -select_streams v:0 \
    -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate -of json "wan-${seed}.mp4"
done
```

## 验证

2026-12-07 在 Gemini 单机使用两张 RTX PRO 5000 Blackwell 72 GB，Python 3.12.13、PyTorch 2.14.0+cu130、vLLM 0.34.0、vLLM-Omni 0.34.0。两次请求均返回 HTTP 200，seed 42 转发到 18091，seed 43 转发到 18092。`ffprobe` 确认两个文件均为 H.264 MP4，832×480、17 帧、16 fps。

日志和视频保存在 `$MY_DFS/work/mylws/outputs/vllm-omni-wan-serve/2026-12-07-a14b-router/`。
