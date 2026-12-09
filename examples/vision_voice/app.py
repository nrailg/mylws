import argparse
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import gradio as gr
import numpy as np
import torch
from PIL import Image
from qwen_tts import Qwen3TTSModel
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    pipeline,
)

ASR_MODEL = 'openai/whisper-large-v3-turbo'
VLM_MODEL = 'Qwen/Qwen3-VL-8B-Instruct'
TTS_MODEL = 'Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice'
VOICES = {'Chinese': 'Vivian', 'English': 'Ryan'}
DEVICE = 'cuda:0'


def build_demo(models_dir: Path) -> gr.Blocks:
    """加载三个本地模型并创建单轮看图语音问答界面。"""
    assert torch.cuda.device_count() >= 1, 'Demo 需要一张 CUDA GPU'
    for model in (ASR_MODEL, VLM_MODEL, TTS_MODEL):
        assert (models_dir / model).is_dir(), f'缺少模型目录 {models_dir / model}'

    model_kwargs = {
        'dtype': torch.bfloat16,
        'attn_implementation': 'sdpa',
        'local_files_only': True,
    }
    print(f'Loading {ASR_MODEL}', flush=True)
    asr_path = models_dir / ASR_MODEL
    asr_processor = AutoProcessor.from_pretrained(asr_path, local_files_only=True)
    asr_model = AutoModelForSpeechSeq2Seq.from_pretrained(asr_path, **model_kwargs)
    asr = pipeline(
        'automatic-speech-recognition',
        model=asr_model,
        tokenizer=asr_processor.tokenizer,
        feature_extractor=asr_processor.feature_extractor,
        device=DEVICE,
    )

    print(f'Loading {VLM_MODEL}', flush=True)
    vlm_path = models_dir / VLM_MODEL
    vlm_processor = AutoProcessor.from_pretrained(vlm_path, local_files_only=True)
    vlm = Qwen3VLForConditionalGeneration.from_pretrained(
        vlm_path, device_map=DEVICE, **model_kwargs
    )

    print(f'Loading {TTS_MODEL}', flush=True)
    tts = Qwen3TTSModel.from_pretrained(
        str(models_dir / TTS_MODEL), device_map=DEVICE, **model_kwargs
    )

    def ask(
        image: Image.Image | None, audio_path: str | None, language: str
    ) -> Iterator[tuple[str, str, tuple[int, np.ndarray] | None, str]]:
        # 分段返回结果，让用户在 TTS 合成期间就能读到答案。
        if image is None or audio_path is None:
            raise gr.Error('请上传图片，并录制或上传一段语音。')
        yield '', '', None, '正在识别语音…'
        start = perf_counter()
        transcript = asr(audio_path, generate_kwargs={'task': 'transcribe'})['text'].strip()
        if not transcript:
            raise gr.Error('没有识别到语音，请再试一次。')
        asr_time = perf_counter() - start
        yield transcript, '', None, f'ASR {asr_time:.2f} 秒 · 正在看图回答…'

        start = perf_counter()
        instruction = (
            f"Answer the user's question about the image in {language}. "
            'Use one or two short, complete sentences suitable for speaking aloud.'
        )
        messages = [
            {'role': 'system', 'content': [{'type': 'text', 'text': instruction}]},
            {
                'role': 'user',
                'content': [
                    {'type': 'image', 'image': image},
                    {'type': 'text', 'text': transcript},
                ],
            },
        ]
        inputs = vlm_processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors='pt',
        ).to(DEVICE, torch.bfloat16)
        with torch.inference_mode():
            tokens = vlm.generate(**inputs, max_new_tokens=128, do_sample=False)
        answer = vlm_processor.batch_decode(
            tokens[:, inputs['input_ids'].shape[1] :], skip_special_tokens=True
        )[0].strip()
        if not answer:
            raise gr.Error('模型没有生成回答，请再试一次。')
        vlm_time = perf_counter() - start
        timings = f'ASR {asr_time:.2f} 秒 · VLM {vlm_time:.2f} 秒'
        yield transcript, answer, None, f'{timings} · 正在合成语音…'

        start = perf_counter()
        waves, rate = tts.generate_custom_voice(
            text=answer, language=language, speaker=VOICES[language]
        )
        timings += f' · TTS {perf_counter() - start:.2f} 秒'
        yield transcript, answer, (rate, waves[0]), timings

    theme = gr.themes.Soft(primary_hue='indigo', neutral_hue='slate')
    with gr.Blocks(title='看图问答', theme=theme, analytics_enabled=False) as demo:
        gr.Markdown('# 看图问答\n上传一张图片，再录音或上传语音提问。')
        with gr.Row(equal_height=False):
            with gr.Column():
                picture = gr.Image(
                    label='图片', type='pil', sources=['upload', 'clipboard'], height=300
                )
                question = gr.Audio(
                    label='语音问题（最长 30 秒）',
                    sources=['microphone', 'upload'],
                    type='filepath',
                    max_length=30,
                )
                language = gr.Radio(
                    [('中文', 'Chinese'), ('English', 'English')], value='Chinese', label='回复语言'
                )
                submit = gr.Button('提交问题', variant='primary')
            with gr.Column():
                transcript = gr.Textbox(label='语音转写', lines=2, interactive=False)
                answer = gr.Textbox(label='回答', lines=3, interactive=False)
                speech = gr.Audio(label='语音回复', format='wav', interactive=False)
                status = gr.Markdown()
        submit.click(
            ask, [picture, question, language], [transcript, answer, speech, status], api_name='ask'
        )
    return demo.queue(default_concurrency_limit=1)


def main() -> None:
    """在指定地址启动 Gradio 服务。"""
    parser = argparse.ArgumentParser(description='看图语音问答 Gradio Demo')
    parser.add_argument('--models-dir', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()

    demo = build_demo(args.models_dir)
    demo.launch(server_name=args.host, server_port=args.port, share=False)


if __name__ == '__main__':
    main()
