"""Check predict.py on the GPU host from the same run directory."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import predict


CUDA_PROBE = """
import torch

device = torch.device("cuda:0")
values = torch.ones((32, 32), device=device, dtype=torch.bfloat16)
if (values @ values)[0, 0].item() != 32:
    raise RuntimeError("CUDA matrix multiplication produced an unexpected result")
torch.cuda.synchronize()
free, total = torch.cuda.mem_get_info(device)
print(f"{torch.cuda.get_device_name(device)} | PyTorch {torch.__version__} | "
      f"CUDA {torch.version.cuda} | {free / 2**30:.1f} of {total / 2**30:.1f} GiB free",
      flush=True)
"""


VAE_PROBE = """
from cosmos_framework.inference.common.checkpoints import register_checkpoints
register_checkpoints()
from cosmos_framework.utils.checkpoint_db import download_checkpoint_v2
print("Wan2.2 VAE:", download_checkpoint_v2("pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth"),
      flush=True)
"""


def check_checkpoint(checkpoint):
    """Find missing snapshot files, Git LFS pointers, and missing indexed shards."""
    if not checkpoint.is_dir():
        raise ValueError(f"Checkpoint directory missing: {checkpoint}")
    weights = {".safetensors", ".bin", ".pth", ".pt", ".ckpt", ".distcp"}
    found_weights = False
    for path in checkpoint.rglob("*"):
        if not path.exists():
            raise ValueError(f"Broken checkpoint link: {path}")
        if not path.is_file():
            continue
        if path.suffix in weights:
            found_weights = True
            with path.open("rb") as file:
                header = file.read(64)
            if not header or header.startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"Checkpoint weight is empty or a Git LFS pointer: {path}")
        if path.name.endswith(".index.json"):
            index = json.loads(path.read_text(encoding="utf-8"))
            for shard in set(index.get("weight_map", {}).values()):
                if not (path.parent / shard).is_file():
                    raise ValueError(f"Missing shard {shard} listed in {path}")
    if not found_weights:
        raise ValueError(f"No model weight files found in {checkpoint}")


def check_model(python, checkpoint, entrypoint, cwd, env):
    """Exercise the model CLI imports and a real CUDA operation in its venv."""
    check_checkpoint(checkpoint)
    if not python.is_file():
        raise ValueError(f"Python environment missing: {python}")
    subprocess.run([python, "-c", CUDA_PROBE], cwd=cwd, env=env, check=True)
    result = subprocess.run(
        [python, *entrypoint, "--help"], cwd=cwd, env=env,
        capture_output=True, text=True,
    )
    if result.returncode:
        sys.stderr.write(result.stdout + result.stderr)
        result.check_returncode()


def check_media(source, contact, full, after_end=False):
    """Run real input preparation and comparison in the production output directory."""
    if not source.is_file():
        raise ValueError(f"Video file does not exist: {source}")
    output_dir = predict.ROOT / "outputs" / source.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output_dir).free
    print(f"Output filesystem has {free / 2**30:.1f} GiB free.", flush=True)
    with TemporaryDirectory(prefix="preflight-", dir=output_dir) as temp:
        work = Path(temp)
        if after_end:
            still = predict.last_frame(source, work)
        else:
            still, real = predict.prepare(source, contact, work)
        if full:
            _, cosmos, ltx = predict.generate(still, work)
        else:
            sample = work / "sample.mp4"
            predict.ffmpeg(
                "-loop", "1", "-framerate", "24", "-i", still, "-frames:v", "12",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", sample,
            )
            cosmos = ltx = sample
        if after_end:
            predict.continuation(source, cosmos, ltx, work / "continuation.mp4")
        else:
            predict.compare(real, cosmos, ltx, work / "comparison.mp4")


def main():
    """Run the checks and return a nonzero status on failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--first-contact-frame", type=int, help="Zero-based index")
    mode.add_argument("--after-end", action="store_true", help="Check the after-end mode")
    parser.add_argument(
        "--full", action="store_true",
        help="Run both models with the production settings. Requires production VRAM.",
    )
    args = parser.parse_args()
    stage = "runtime directories"
    try:
        env = predict.inference_env()
        cache = Path(env["XDG_CACHE_HOME"])
        cache.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=env["TMPDIR"]), TemporaryDirectory(dir=cache):
            pass
        stage = "Cosmos environment and checkpoint"
        print(stage, flush=True)
        check_model(
            predict.COSMOS_PYTHON, predict.COSMOS_CHECKPOINT,
            predict.COSMOS_ENTRYPOINT, predict.COSMOS_REPO, env,
        )
        # Cosmos fetches this VAE while loading; jobs are offline, so it must be cached.
        subprocess.run(
            [predict.COSMOS_PYTHON, "-c", VAE_PROBE], cwd=predict.COSMOS_REPO, env=env, check=True,
        )
        stage = "LTX environment and checkpoint"
        print(stage, flush=True)
        if not (predict.LTX_CHECKPOINT / "model_index.json").is_file():
            raise ValueError(f"LTX pipeline configuration missing in {predict.LTX_CHECKPOINT}")
        check_model(
            predict.LTX_PYTHON, predict.LTX_CHECKPOINT,
            [predict.LTX_SCRIPT], predict.ROOT, env,
        )
        stage = "media pipeline and model inference" if args.full else "media pipeline"
        print(stage, flush=True)
        check_media(args.video.resolve(), args.first_contact_frame, args.full, args.after_end)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Preflight failed during {stage}: {error}", file=sys.stderr)
        return 1
    if args.full:
        print("Preflight passed with both models at production settings.")
    else:
        print("Preflight passed for setup and media. Model loading and production VRAM remain unverified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
