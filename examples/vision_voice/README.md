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
