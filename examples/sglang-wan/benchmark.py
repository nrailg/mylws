import argparse
import json
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from diffusers import UniPCMultistepScheduler
from diffusers.utils import export_to_video
from sglang.multimodal_gen import DiffGenerator

from diffusers_baseline import DEFAULT_PROMPT, load_pipeline
from my_wan import (
    enable_dit_layerwise_offload,
    enable_token_major_patches,
    encode_conditioning,
    generate_video,
)


FLOW_SHIFT = 12.0
FPS = 16


def verify_video(path, args):
    probe = subprocess.check_output(
        [
            'ffprobe',
            '-v',
            'error',
            '-select_streams',
            'v:0',
            '-count_frames',
            '-show_entries',
            'stream=codec_name,width,height,avg_frame_rate,nb_read_frames',
            '-of',
            'json',
            str(path),
        ],
        text=True,
    )
    (stream,) = json.loads(probe)['streams']
    assert stream['codec_name'] == 'h264', (path, stream)
    assert (stream['width'], stream['height']) == (args.width, args.height), (path, stream)
    assert int(stream['nb_read_frames']) == args.num_frames, (path, stream)
    assert stream['avg_frame_rate'] == f'{FPS}/1', (path, stream)


def measure(args, render):
    samples = []
    placement = '-resident' if args.dit_resident else ''
    if args.dit_layerwise_offload:
        placement = '-layerwise'
    weights = '-pinned' if args.pin_offload else ''
    layout = '-token-major' if args.token_major else ''
    kv = '-text-kv' if args.text_kv_cache else ''
    ops = '-fused-dit' if args.fused_dit_ops else ''
    attention = '-cudnn' if args.dit_cudnn_sdpa else ''
    gelu = '-fused-gelu' if args.fused_linear_gelu else ''
    vae = '-vae-channels-last' if args.vae_channels_last else ''
    text = '-conditioning-cache' if args.conditioning_cache else ''
    prefix = f'{args.backend}-{args.gpus}gpu{placement}{weights}{layout}{kv}{ops}{attention}{gelu}{vae}{text}'
    for index in range(args.runs + 1):
        name = 'warmup' if index == 0 else f'run-{index}'
        path = args.output_dir / f'{prefix}-{name}.mp4'
        start = perf_counter()
        render(path)
        seconds = perf_counter() - start
        verify_video(path, args)
        print(f'{name} seconds={seconds:.3f} file={path}', flush=True)
        if index:
            samples.append(seconds)
    print(f'median_seconds={median(samples):.3f}', flush=True)


def benchmark_diffusers(args, sampling):
    device = torch.device('cuda:0')
    snapshot_offload = args.backend == 'mylws'
    start = perf_counter()
    pipe = load_pipeline(args.model_path, device, model_cpu_offload=not snapshot_offload)
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=FLOW_SHIFT
    )
    pipe.set_progress_bar_config(disable=True)
    if args.token_major:
        enable_token_major_patches(pipe)
    if args.fused_dit_ops:
        from my_wan.dit_kernels import enable_fused_dit_ops

        enable_fused_dit_ops(pipe, cudnn_sdpa=args.dit_cudnn_sdpa)
    if args.fused_linear_gelu:
        from my_wan.dit_kernels import enable_fused_linear_gelu

        enable_fused_linear_gelu(pipe)
    if args.vae_channels_last:
        torch.nn.utils.convert_conv3d_weight_memory_format(pipe.vae, torch.channels_last_3d)
    if args.pin_offload:
        components = [pipe.text_encoder, pipe.vae]
        if not args.dit_resident and not args.dit_layerwise_offload:
            components.extend((pipe.transformer, pipe.transformer_2))
        for component in components:
            for weight in component.parameters():
                weight.data = weight.detach().pin_memory()
    if args.dit_resident:
        pipe.transformer.to(device, non_blocking=True)
        pipe.transformer_2.to(device, non_blocking=True)
    if args.dit_layerwise_offload:
        enable_dit_layerwise_offload(pipe, device, pin_weights=args.pin_offload)
    torch.cuda.synchronize(device)
    print(f'load_seconds={perf_counter() - start:.3f}', flush=True)
    conditioning = None

    def render(path):
        nonlocal conditioning
        if args.conditioning_cache and conditioning is None:
            conditioning = encode_conditioning(
                pipe,
                sampling['prompt'],
                sampling['negative_prompt'],
                device,
                snapshot_offload=snapshot_offload,
            )
        frames = generate_video(
            pipe,
            **sampling,
            generator=torch.Generator(device=device).manual_seed(args.seed),
            snapshot_offload=snapshot_offload,
            dit_layerwise_offload=args.dit_layerwise_offload,
            text_kv_cache=args.text_kv_cache,
            conditioning=conditioning,
        )
        torch.cuda.synchronize(device)
        assert frames.shape == (args.num_frames, args.height, args.width, 3), frames.shape
        export_to_video(frames, str(path), fps=FPS)

    torch.cuda.reset_peak_memory_stats(device)
    measure(args, render)
    print(f'peak_allocated_gib={torch.cuda.max_memory_allocated(device) / 2**30:.3f}', flush=True)
    print(f'peak_reserved_gib={torch.cuda.max_memory_reserved(device) / 2**30:.3f}', flush=True)


def benchmark_sglang(args, sampling):
    options = dict(
        model_path=str(args.model_path),
        backend='sglang',
        num_gpus=args.gpus,
        tp_size=4 if args.gpus == 8 else 1,
        cfg_parallel_degree=2 if args.gpus == 8 else 1,
        sp_degree=1,
        use_fsdp_inference=False,
        component_precisions={'text_encoder': 'bf16'},
        enable_torch_compile=False,
        warmup_mode='off',
    )
    if args.sglang_profile == 'auto':
        options.update(performance_mode='auto')
    elif args.sglang_profile in ('resident', 'resident-compile'):
        options.update(
            performance_mode='speed',
            component_residency={
                'dit': 'resident',
                'text_encoder': 'snapshot-offload',
                'vae': 'snapshot-offload',
            },
            component_attention_backends={
                'transformer': 'torch_cudnn_sdpa',
                'transformer_2': 'torch_cudnn_sdpa',
            },
        )
        if args.sglang_profile == 'resident-compile':
            options.update(
                enable_torch_compile=True,
                regional_compile=True,
                offload_during_compile=False,
            )
    else:
        dit_placement = 'resident' if args.gpus == 8 or args.dit_resident else 'component-offload'
        vae_placement = 'resident' if args.gpus == 8 else 'component-offload'
        options.update(
            performance_mode='manual',
            attention_backend='torch_sdpa',
            component_residency={
                'dit': dit_placement,
                'text_encoder': 'component-offload',
                'vae': vae_placement,
            },
            disable_conditioning_cache=True,
        )

    start = perf_counter()
    with DiffGenerator.from_pretrained(**options) as generator:
        print(f'load_seconds={perf_counter() - start:.3f}', flush=True)

        def render(path):
            result = generator.generate(
                sampling_params_kwargs={
                    **sampling,
                    'guidance_scale': 4.0,
                    'guidance_scale_2': 3.0,
                    'flow_shift': FLOW_SHIFT,
                    'fps': FPS,
                    'seed': args.seed,
                    'generator_device': 'cuda',
                    'quality': 'lossless',
                    'x264_preset': 'medium',
                    'save_output': True,
                    'output_path': str(path.parent),
                    'output_file_name': path.name,
                }
            )
            assert result is not None, path
            assert result.size == (args.height, args.width, args.num_frames), result.size
            assert Path(result.output_file_path) == path, result.output_file_path

        measure(args, render)


def main():
    parser = argparse.ArgumentParser(description='Measure Wan2.2 latency through MP4 export.')
    parser.add_argument('backend', choices=('diffusers', 'mylws', 'sglang'))
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--gpus', type=int, choices=(1, 8), default=1)
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument('--dit-resident', action='store_true', help='Keep both DiTs on GPU.')
    placement.add_argument(
        '--dit-layerwise-offload', action='store_true', help='Prefetch DiT blocks from CPU.'
    )
    parser.add_argument('--pin-offload', action='store_true', help='Pin offloaded CPU weights.')
    parser.add_argument(
        '--token-major', action='store_true', help='Use contiguous DiT patch tokens.'
    )
    parser.add_argument(
        '--text-kv-cache', action='store_true', help='Reuse text K/V within each request.'
    )
    parser.add_argument(
        '--conditioning-cache', action='store_true', help='Reuse the prompt encoding across runs.'
    )
    parser.add_argument(
        '--fused-dit-ops', action='store_true', help='Use fused DiT pointwise operations.'
    )
    parser.add_argument(
        '--dit-cudnn-sdpa',
        action='store_true',
        help='Use cuDNN SDPA with fused DiT self-attention.',
    )
    parser.add_argument(
        '--fused-linear-gelu', action='store_true', help='Use the fused DiT FFN linear and GELU.'
    )
    parser.add_argument(
        '--vae-channels-last', action='store_true', help='Use channels-last Conv3d weights in VAE.'
    )
    parser.add_argument(
        '--sglang-profile',
        choices=('reference', 'auto', 'resident', 'resident-compile'),
        default='reference',
        help='Select the SGLang runtime configuration.',
    )
    parser.add_argument('--width', type=int, default=832)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--num-frames', type=int, default=17)
    parser.add_argument('--num-inference-steps', type=int, default=4)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    assert args.runs > 0
    assert args.backend == 'sglang' or args.gpus == 1
    assert not args.dit_resident or args.backend != 'diffusers'
    assert not args.dit_layerwise_offload or args.backend == 'mylws'
    assert not args.pin_offload or args.backend == 'mylws'
    assert not args.token_major or args.backend == 'mylws'
    assert not args.text_kv_cache or args.backend == 'mylws'
    assert not args.conditioning_cache or args.backend == 'mylws'
    assert not args.fused_dit_ops or args.backend == 'mylws'
    assert not args.dit_cudnn_sdpa or args.fused_dit_ops
    assert not args.fused_linear_gelu or args.backend == 'mylws'
    assert not args.vae_channels_last or args.backend == 'mylws'
    if args.sglang_profile != 'reference':
        assert args.backend == 'sglang' and args.gpus == 1 and not args.dit_resident
        args.dit_resident = args.sglang_profile in ('resident', 'resident-compile')
    assert torch.cuda.device_count() == args.gpus
    assert (args.model_path / 'model_index.json').is_file(), args.model_path
    args.output_dir = args.output_dir.resolve()
    if args.sglang_profile != 'reference':
        args.output_dir /= args.sglang_profile
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sampling = {
        'prompt': DEFAULT_PROMPT,
        'negative_prompt': '',
        'width': args.width,
        'height': args.height,
        'num_frames': args.num_frames,
        'num_inference_steps': args.num_inference_steps,
    }
    print(
        f'{args.backend} gpus={args.gpus} {args.width}x{args.height} '
        f'frames={args.num_frames} steps={args.num_inference_steps} seed={args.seed} '
        f'dit_resident={args.dit_resident or args.gpus == 8} '
        f'dit_layerwise_offload={args.dit_layerwise_offload} pin_offload={args.pin_offload} '
        f'token_major={args.token_major} text_kv_cache={args.text_kv_cache} '
        f'conditioning_cache={args.conditioning_cache} '
        f'fused_dit_ops={args.fused_dit_ops} dit_cudnn_sdpa={args.dit_cudnn_sdpa} '
        f'fused_linear_gelu={args.fused_linear_gelu} '
        f'vae_channels_last={args.vae_channels_last} '
        f'sglang_profile={args.sglang_profile}',
        flush=True,
    )
    if args.backend == 'sglang':
        benchmark_sglang(args, sampling)
    else:
        benchmark_diffusers(args, sampling)


if __name__ == '__main__':
    main()
