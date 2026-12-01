"""Compare recorded and generated crash footage on a CUDA host.

Run bash setup.sh CUDA_GROUP once, then python3 predict.py VIDEO
[--first-contact-frame INDEX | --after-end | --next NEXT_VIDEO].
"""

import argparse
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
# Use the FFmpeg bundled with the project when the system has none.
if (ROOT / ".ffmpeg/bin").is_dir():
    os.environ["PATH"] = f"{ROOT / '.ffmpeg/bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    if (ROOT / ".ffmpeg/etc/fonts/fonts.conf").is_file():
        os.environ.setdefault("FONTCONFIG_FILE", str(ROOT / ".ffmpeg/etc/fonts/fonts.conf"))
COSMOS_REPO = ROOT / "cosmos-framework"
COSMOS_CHECKPOINT = ROOT / "checkpoints/Cosmos3-Edge"
COSMOS_PYTHON = COSMOS_REPO / ".venv/bin/python"
COSMOS_ENTRYPOINT = ["-m", "cosmos_framework.scripts.inference"]
LTX_CHECKPOINT = ROOT / "checkpoints/LTX-Video"
LTX_PYTHON = ROOT / ".venv-ltx/bin/python"
LTX_SCRIPT = Path(__file__).with_name("generate_ltx.py").resolve()
# Scores predictions against the real outcome; runs in the Cosmos environment.
EVAL_SCRIPT = Path(__file__).with_name("evaluate.py").resolve()
PROMPT = "Continue this fixed-camera shot."
SEED = "42"


def ffmpeg(*args):
    """Run FFmpeg and stop on media errors."""
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-y", *args],
        check=True,
    )


def video_stream(path, *options):
    """Return FFprobe metadata for the first video stream."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", *options,
         "-show_streams", "-of", "json", path],
        capture_output=True, text=True, check=True,
    )
    streams = json.loads(result.stdout)["streams"]
    if not streams:
        raise ValueError(f"No video stream in {path}")
    return streams[0]


def prepare(source, contact, work):
    """Extract the model input and prepare the recorded comparison panel."""
    frame_count = int(video_stream(source, "-count_frames").get("nb_read_frames", 0))
    real_is_still = contact is None
    if real_is_still:
        contact = frame_count - 1
    if not 1 <= contact < frame_count:
        raise ValueError(
            f"First contact must have a preceding frame. Source has {frame_count} frames "
            "and the index is zero-based."
        )

    still = work / "pre_impact.png"
    ffmpeg(
        "-i", source, "-map", "0:v:0", "-vf", f"trim=start_frame={contact - 1}",
        "-frames:v", "1", "-update", "1", still,
    )

    if real_is_still:
        real = work / "real.png"
        ffmpeg(
            "-i", source, "-map", "0:v:0", "-vf", f"trim=start_frame={contact}",
            "-frames:v", "1", "-update", "1", real,
        )
    else:
        real = work / "real.mp4"
        ffmpeg(
            "-i", source, "-map", "0:v:0",
            "-vf", f"trim=start_frame={contact - 1},setpts=PTS-STARTPTS,"
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-an", "-fps_mode", "passthrough", "-enc_time_base", "1:90000",
            "-video_track_timescale", "90000", "-c:v", "libx264", "-crf", "16", real,
        )
    print(f"First contact frame: {contact}. Model input frame: {contact - 1}.", flush=True)
    return still, real


def inference_env():
    """Return the offline environment used by both inference processes."""
    cache = ROOT / "cache"
    hf_home = cache / "huggingface"
    temp = ROOT / "tmp"
    temp.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        TMPDIR=str(temp),
        XDG_CACHE_HOME=str(cache),
        HF_HOME=str(hf_home),
        HF_HUB_CACHE=str(hf_home / "hub"),
        HF_XET_CACHE=str(hf_home / "xet"),
        HF_TOKEN_PATH=str(hf_home / "token"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CUDA_CACHE_PATH=str(cache / "cuda"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCH_HOME=str(cache / "torch"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"),
        # Cosmos resolves the Wan2.2 VAE with `uv run hf download`; setup.sh prepared
        # that environment and file, so uv must find both without network access.
        PATH=f"{ROOT / '.venv-uv/bin'}{os.pathsep}{os.environ.get('PATH', '')}",
        IMAGINAIRE_HF_CLI_ENVIRONMENT=str(ROOT / ".venv-hfcli"),
        UV_CACHE_DIR=str(cache / "uv"),
        UV_PYTHON_INSTALL_DIR=str(cache / "uv-python"),
        UV_PYTHON_PREFERENCE="only-managed",
        UV_OFFLINE="1",
    )
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK"):
        env.pop(key, None)
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return env


def generate(still, work, seed=SEED):
    """Run Cosmos and LTX sequentially using their own Python environments.

    Both models get the same input frame and the same short prompt.
    """
    env = inference_env()
    spec = work / "crash.json"
    spec.write_text(json.dumps({
        "model_mode": "image2video",
        "vision_path": str(still),
        "prompt": PROMPT,
        "prompt_upsampling": False,
        "resolution": "480",
        "aspect_ratio": "16,9",
        "num_frames": 121,
        "fps": 24,
    }), encoding="utf-8")
    print("Generating with Cosmos 3 Edge", flush=True)
    subprocess.run([
        COSMOS_PYTHON, *COSMOS_ENTRYPOINT,
        "--parallelism-preset=latency", "--no-guardrails",
        "--checkpoint-path", COSMOS_CHECKPOINT, "--seed", str(seed),
        "-i", spec, "-o", work / "cosmos",
    ], cwd=COSMOS_REPO, env=env, check=True)
    cosmos = work / "cosmos/crash/vision.mp4"
    video_stream(cosmos)

    print("Generating with LTX-Video", flush=True)
    ltx = work / "ltx.mp4"
    subprocess.run([
        LTX_PYTHON, LTX_SCRIPT, LTX_CHECKPOINT, still, ltx,
        "--prompt", PROMPT, "--seed", str(seed),
    ], cwd=ROOT, env=env, check=True)
    return cosmos, ltx


def duration(clip):
    """Return the playback length of a video in seconds."""
    stream = video_stream(clip)
    return int(stream["duration_ts"]) * Fraction(stream["time_base"])


def panel(fps, label):
    """Filter chain that fits one clip into a labelled 832x528 panel."""
    return (
        f"setpts=PTS-STARTPTS,fps={fps}:start_time=0:round=up,"
        "scale=w='trunc(min(832,480*dar)/2)*2':h='trunc(min(480,832/dar)/2)*2',"
        "setsar=1,pad=832:480:(ow-iw)/2:(oh-ih)/2,pad=832:528:0:48,"
        "drawtext=font=Sans:"
        f"text='{label}':fontcolor=white:fontsize=26:"
        "x=(w-tw)/2:y=(48-th)/2,format=yuv420p"
    )


def compare(real, cosmos, ltx, output):
    """Render the three panels for the duration of the shortest video clip."""
    fps = 48
    inputs, filters, durations = [], [], []
    labels = ("Real", "Cosmos 3 Edge", "LTX-Video")
    for i, (clip, label) in enumerate(zip((real, cosmos, ltx), labels)):
        if clip.suffix == ".png":
            label = "Real (last frame)"
            inputs.extend(["-loop", "1", "-framerate", str(fps)])
        else:
            durations.append(duration(clip))

        inputs.extend(["-i", clip])
        filters.append(f"[{i}:v:0]{panel(fps, label)}[panel{i}]")

    frames = int(min(durations) * fps)
    if frames < 1:
        raise ValueError("The clips have no shared playback interval.")
    filters.append("[panel0][panel1][panel2]hstack=inputs=3:shortest=1[comparison]")
    ffmpeg(
        *inputs, "-filter_complex_threads", "1", "-filter_complex", ";".join(filters),
        "-map", "[comparison]", "-frames:v", str(frames), "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", output,
    )
    stream = video_stream(output)
    if int(stream["nb_frames"]) != frames:
        raise RuntimeError("The comparison ended before the expected frame count.")


def last_frame(source, work):
    """Extract the final frame of the source as the model input."""
    frame_count = int(video_stream(source, "-count_frames").get("nb_read_frames", 0))
    if frame_count < 1:
        raise ValueError(f"No decodable frames in {source}")
    still = work / "last_frame.png"
    ffmpeg(
        "-i", source, "-map", "0:v:0", "-vf", f"trim=start_frame={frame_count - 1}",
        "-frames:v", "1", "-update", "1", still,
    )
    print(f"Model input: last frame {frame_count - 1}.", flush=True)
    return still


def continuation(source, cosmos, ltx, output, after=None):
    """Play the whole source, then each continuation, side by side.

    With `after`, the real outcome gets its own panel, left of the predictions.
    """
    fps = 30
    endings = [(cosmos, "Cosmos 3 Edge prediction"), (ltx, "LTX-Video prediction")]
    if after is not None:
        endings.insert(0, (after, "Real outcome"))
    count = len(endings)
    filters = [f"[0:v:0]split={count}" + "".join(f"[real{i}]" for i in range(count))]
    for i, (_, name) in enumerate(endings):
        filters += [
            f"[real{i}]{panel(fps, 'Real video')}[before{i}]",
            f"[{i + 1}:v:0]{panel(fps, name)}[after{i}]",
            # The shorter ending holds its last frame until the longest one ends.
            f"[before{i}][after{i}]concat=n=2:v=1:a=0,tpad=stop=-1:stop_mode=clone[panel{i}]",
        ]
    filters.append(
        "".join(f"[panel{i}]" for i in range(count)) + f"hstack=inputs={count}[continuation]"
    )
    frames = round((duration(source) + max(duration(clip) for clip, _ in endings)) * fps)
    inputs = [arg for clip, _ in endings for arg in ("-i", clip)]
    ffmpeg(
        "-i", source, *inputs,
        "-filter_complex_threads", "1", "-filter_complex", ";".join(filters),
        "-map", "[continuation]", "-frames:v", str(frames), "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", output,
    )
    if int(video_stream(output)["nb_frames"]) != frames:
        raise RuntimeError("The continuation ended before the expected frame count.")


def real_outcome(still, after, work):
    """Join the model input frame and the real outcome into one clip.

    Frame 0 is then the input frame for the real clip and for both predictions,
    which is how compare() lines the three panels up.
    """
    stream = video_stream(after)
    rate = stream["r_frame_rate"]
    width = int(stream["width"]) // 2 * 2
    height = int(stream["height"]) // 2 * 2
    size = f"scale={width}:{height},setsar=1,format=yuv420p"
    real = work / "real.mp4"
    ffmpeg(
        "-framerate", rate, "-i", still, "-i", after,
        "-filter_complex", f"[0:v:0]{size}[still];[1:v:0]{size}[after];"
        "[still][after]concat=n=2:v=1:a=0[real]",
        "-map", "[real]", "-r", rate, "-an", "-c:v", "libx264", "-crf", "16", real,
    )
    return real


def score(still, after, cosmos, ltx, work):
    """Compute the metrics against the real outcome; return the files written."""
    subprocess.run([
        COSMOS_PYTHON, "-I", EVAL_SCRIPT, "score", "--still", still, "--real", after,
        "--model", f"Cosmos 3 Edge={cosmos}", "--model", f"LTX-Video={ltx}",
        "--output-dir", work,
    ], cwd=ROOT, env=inference_env(), check=True)
    return work / "metrics.json", work / "metrics_per_frame.csv"


def main():
    """Validate the inputs, run both models, and publish the comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input video on the GPU host")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--first-contact-frame", type=int, help="Zero-based index (default: last frame)")
    mode.add_argument(
        "--after-end", action="store_true",
        help="Predict from the last frame and play the whole video before each prediction",
    )
    mode.add_argument(
        "--next", type=Path, metavar="NEXT_VIDEO",
        help="Predict from the last frame and score the predictions against this real "
             "outcome, which must start right after the input video ends",
    )
    parser.add_argument("--seed", type=int, default=int(SEED), help=f"Generation seed (default: {SEED})")
    parser.add_argument(
        "--output-dir", type=Path,
        help="Where to save the results (default: outputs/VIDEO_NAME)",
    )
    args = parser.parse_args()
    source = args.video.resolve()
    if not source.is_file():
        parser.error(f"Video file does not exist: {source}")
    if args.next is not None and not args.next.is_file():
        parser.error(f"Video file does not exist: {args.next}")

    for python, checkpoint in ((COSMOS_PYTHON, COSMOS_CHECKPOINT), (LTX_PYTHON, LTX_CHECKPOINT)):
        if not python.is_file():
            parser.error(f"Set up the Python environment at {python.parent.parent}")
        if not checkpoint.is_dir():
            parser.error(f"Download the model checkpoint to {checkpoint}")

    output_dir = (args.output_dir or ROOT / "outputs" / source.stem).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        work = Path(temp_dir)
        if args.next is not None:
            after = args.next.resolve()
            still = last_frame(source, work)
            cosmos, ltx = generate(still, work, args.seed)
            real = real_outcome(still, after, work)
            compared = work / "comparison.mp4"
            compare(real, cosmos, ltx, compared)
            continued = work / "continuation.mp4"
            continuation(source, cosmos, ltx, continued, after=after)
            metrics, per_frame = score(still, after, cosmos, ltx, work)
            results = {
                still: "model_input.png", real: "real.mp4",
                cosmos: "cosmos.mp4", ltx: "ltx.mp4",
                compared: "comparison.mp4", continued: "continuation.mp4",
                metrics: "metrics.json", per_frame: "metrics_per_frame.csv",
            }
        elif args.after_end:
            still = last_frame(source, work)
            cosmos, ltx = generate(still, work, args.seed)
            rendered = work / "continuation.mp4"
            continuation(source, cosmos, ltx, rendered)
            results = {
                still: "last_frame.png",
                cosmos: "cosmos_after_end.mp4",
                ltx: "ltx_after_end.mp4", rendered: "continuation.mp4",
            }
        else:
            still, real = prepare(source, args.first_contact_frame, work)
            cosmos, ltx = generate(still, work, args.seed)
            rendered = work / "comparison.mp4"
            compare(real, cosmos, ltx, rendered)
            results = {
                still: "model_input.png", real: f"real{real.suffix}",
                cosmos: "cosmos.mp4", ltx: "ltx.mp4", rendered: "comparison.mp4",
            }
        # Keep every piece, not only the final video.
        for path, name in results.items():
            path.replace(output_dir / name)
    for name in results.values():
        print(output_dir / name)


if __name__ == "__main__":
    main()
