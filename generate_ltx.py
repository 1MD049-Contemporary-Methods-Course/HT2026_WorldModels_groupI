"""Generate a video from one still using a local LTX-Video checkpoint."""

import argparse

import torch
from diffusers import LTXImageToVideoPipeline
from diffusers.utils import export_to_video, load_image


def main():
    """Load the pretrained pipeline and write a single MP4."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("image")
    parser.add_argument("output")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    image = load_image(args.image)
    scale = min(832 / image.width, 480 / image.height)
    # LTX's VAE requires both dimensions to be multiples of 32.
    width = max(32, round(image.width * scale / 32) * 32)
    height = max(32, round(image.height * scale / 32) * 32)
    fps = 24
    pipeline = LTXImageToVideoPipeline.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, local_files_only=True,
        use_safetensors=True,
    )
    pipeline.enable_model_cpu_offload()
    pipeline.vae.enable_tiling()
    frames = pipeline(
        image=image,
        prompt=args.prompt,
        width=width,
        height=height,
        num_frames=81,
        frame_rate=fps,
        num_inference_steps=50,
        generator=torch.Generator().manual_seed(args.seed),
    ).frames[0]
    export_to_video(frames, args.output, fps=fps)


if __name__ == "__main__":
    main()
