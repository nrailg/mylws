# 看图问答

上传一张图片，再录音或上传一段不超过 30 秒的语音。Whisper Turbo 转写问题，Qwen3-VL 根据图片和转写生成回答，Qwen3-TTS 合成可播放的 WAV。界面依次显示转写、回答和语音，并显示每个阶段的耗时。回复语言可选中文（Vivian）与英文（Ryan）。

| 阶段 | 权重 | 许可 |
| --- | --- | --- |
| ASR | [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | MIT |
| VLM | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Apache-2.0 |
| TTS | [Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) | Apache-2.0 |

## 启动

在 Linux 的独立 venv 中安装匹配的 PyTorch、TorchVision、TorchAudio 和 [requirements.txt](requirements.txt)。系统需提供 `ffmpeg`。Gemini 上使用 Python 3.12、PyTorch 2.11.0+cu128、TorchVision 0.26.0+cu128 和 TorchAudio 2.11.0+cu128。

```bash
uv pip install -r examples/vision_voice/requirements.txt
```

`MODEL_DIR` 指向按 Hugging Face 仓库名组织的目录。使用 Gemini 上已准备好的权重时，设为当前用户的 `$MY_DFS/hf-hub`。从空目录下载时，可运行以下命令。Qwen3-TTS 使用模型目录下的 `speech_tokenizer/`。

```bash
hf download openai/whisper-large-v3-turbo --local-dir "$MODEL_DIR/openai/whisper-large-v3-turbo" \
  --include '*.json' --include '*.txt' --include '*.safetensors'
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir "$MODEL_DIR/Qwen/Qwen3-VL-8B-Instruct"
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --local-dir "$MODEL_DIR/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
```

三个模型共用一张 GPU，使用 BF16 和 SDPA。Gemini 上使用对外开放的 8080 端口，页面地址为 `http://$__HOST_IP__:8080`。浏览器直接录音需要受信任的 HTTPS 或 localhost。普通 HTTP 页面也可上传录好的语音。

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
  python examples/vision_voice/app.py --models-dir "$MODEL_DIR" --host 0.0.0.0 --port 8080
```

## 在 Mac 上转发并录音

Gemini 的 HTTP 地址可以上传音频。要在网页里直接录音，可以让浏览器打开 Mac 上的 `127.0.0.1`，由本地 HTTP 反向代理把请求转发到 Gemini 的 8080 端口。

先在 Gemini 容器里运行 `printf '%s\n' "$__HOST_IP__"`。在能够访问 Gemini 的 Mac 上打开终端，填入该地址并用 Node.js 20 运行以下命令。

```bash
export GEMINI_HOST='<Gemini worker 的 __HOST_IP__>'
export LOCAL_PORT=7860

node <<'JS'
const http = require("node:http");

const geminiHost = process.env.GEMINI_HOST;
const geminiPort = 8080;
const localHost = "127.0.0.1";
const localPort = Number(process.env.LOCAL_PORT ?? "7860");
const localAddress = `${localHost}:${localPort}`;

http.createServer((request, response) => {
  const upstream = http.request({
    hostname: geminiHost,
    port: geminiPort,
    method: request.method,
    path: request.url,
    headers: {
      ...request.headers,
      host: `${geminiHost}:${geminiPort}`,
      "x-forwarded-host": localAddress,
      "x-forwarded-proto": "http",
    },
  }, (reply) => {
    response.writeHead(reply.statusCode, reply.headers);
    reply.on("error", () => response.destroy());
    reply.pipe(response);
  });

  upstream.on("error", () => {
    if (response.headersSent) {
      response.destroy();
    } else {
      response.writeHead(502);
      response.end("Gemini Gradio is unavailable.\n");
    }
  });
  response.on("close", () => upstream.destroy());
  request.pipe(upstream);
}).listen(localPort, localHost, () => console.log(`http://${localAddress}`));
JS
```

在这台 Mac 的浏览器里打开终端打印的地址，默认是 `http://127.0.0.1:7860`。点击麦克风录音，首次弹窗时选择允许。Mac 上的端口可以改为 `8080` 或其他空闲端口，Gemini 仍使用 `8080`。转发在终端前台运行，按 `Ctrl+C` 停止。

代理用 Gemini 的地址作为上游 `Host`，并通过 `X-Forwarded-Host` 告诉 Gradio 浏览器使用的本地地址，让接口请求和 WAV 下载都走本地入口。

## 调用 Gradio API

`/ask` 接收图片、音频和回复语言，返回转写、回答、WAV 路径和每个阶段的耗时。

```python
import os

from gradio_client import Client, handle_file

client = Client(f"http://{os.environ['__HOST_IP__']}:8080")
transcript, answer, wav_path, timing = client.predict(
    handle_file("cup.png"), handle_file("question.wav"), "Chinese", api_name="/ask"
)
print(transcript, answer, wav_path, timing, sep="\n")
```

## Gemini 验证

2026-12-01 在一张 RTX PRO 5000 72 GB 上验证中英文两条请求。中文问题的图片里是蓝杯，英文问题的图片里是红杯，两个回答均正确，分别生成 2.80 秒和 3.04 秒的 24 kHz WAV。测试结束时显存用量约 20.7 GiB。Mac 通过 8080 完成一条中文请求，三个推理阶段合计 5.48 秒。

记录在 `$MY_DFS/work/mylws/outputs/vision_voice/20261201-yhzdt1/smoke.log`。
