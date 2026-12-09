import argparse
from pathlib import Path
from time import perf_counter

import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

from my_wan import generate_video


DEFAULT_PROMPT = 'A red tram moves through a quiet street at dusk.'


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate a video with the Wan2.2 Diffusers baseline.'
    )
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('wan22-diffusers.mp4'))
    parser.add_argument('--prompt', default=DEFAULT_PROMPT)
    parser.add_argument('--negative-prompt', default='')
    parser.add_argument('--width', type=int, default=832)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--num-frames', type=int, default=17)
    parser.add_argument('--num-inference-steps', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def load_pipeline(
    model_path: Path, device: torch.device, *, model_cpu_offload: bool = True
) -> WanPipeline:
    vae = AutoencoderKLWan.from_pretrained(
        model_path, subfolder='vae', torch_dtype=torch.float32, local_files_only=True
    )
    pipe = WanPipeline.from_pretrained(
        model_path, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True
    )
    if model_cpu_offload:
        pipe.enable_model_cpu_offload(device=device)
    return pipe


def main():
    args = parse_args()
    assert (args.model_path / 'model_index.json').is_file(), args.model_path
    device = torch.device('cuda:0')
    start = perf_counter()
    pipe = load_pipeline(args.model_path, device)
    print(f'load_seconds={perf_counter() - start:.3f}', flush=True)

    generator = torch.Generator(device=device).manual_seed(args.seed)
    start = perf_counter()
    frames = generate_video(
        pipe,
        args.prompt,
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        generator=generator,
    )
    torch.cuda.synchronize(device)
    print(f'generation_seconds={perf_counter() - start:.3f}', flush=True)
    assert frames.shape == (args.num_frames, args.height, args.width, 3), frames.shape

    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(args.output), fps=16)
    print(args.output)


if __name__ == '__main__':
    main()
