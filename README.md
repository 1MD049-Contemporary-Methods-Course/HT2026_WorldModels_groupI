# World Models for Future Video Prediction

Course project for *Contemporary Methods in Visual Data Processing*
(Uppsala University, HT2026).

The project compares three image-to-video approaches on the same video clips:

- **V-JEPA 2** predicts future latent representations, without generating pixels.
- **Cosmos 3 Edge** generates a possible future from the last input frame.
- **LTX-Video** provides a second, independent generative prediction.

The project includes visual comparisons, quantitative evaluation, latent-space
analysis, and scripts for running the experiments on UPPMAX.

## What has been done

### Generative comparison pipeline

The main pipeline predicts a continuation of a real video with Cosmos 3 Edge and
LTX-Video:

- extracts the frame immediately before or after a selected contact point;
- generates 121-frame, 24 FPS continuations with a fixed-camera prompt;
- renders the real clip and both model predictions into a labelled side-by-side
  comparison video;
- supports prediction from the last frame of a clip, prediction after a specific
  frame, and scoring against a separately supplied real outcome;
- evaluates multiple random seeds and aggregates the results.

The evaluation compares prediction and real footage frame by frame using LPIPS,
PSNR, SSIM, optical-flow error, motion ratio, and background pixel error. It
produces `metrics.json`, `metrics_per_frame.csv`, `summary.csv`, `summary.md`,
and an LPIPS-over-time plot.

### V-JEPA 2 latent forecasting

The V-JEPA 2 work is kept in `vjepa/`. It:

- loads a pretrained V-JEPA 2 ViT-L model without fine-tuning;
- encodes context frames and predicts future latent positions in one forward pass;
- compares predictions with retrieval and copy-last baselines;
- trains small CNN decoders for pixel-space visualisation;
- supports training the decoder only on past frames to reduce test leakage;
- provides latent change maps, nearest-neighbour retrieval, infilling, PSNR,
  SSIM, and LPIPS diagnostics;
- can use the official V-JEPA 2 ViT-g decoder checkpoint.

Observed on the crash and physics clips:

- static content is largely preserved;
- object motion is often not continued accurately;
- predicted latents tend to converge toward a blurred or averaged outcome;
- latent predictions can outperform copy-last baselines even where the decoded
  video is not visually sharp.

These observations are qualitative, and the tested clips are limited. The
project is not a large-scale benchmark.

## Repository structure

| Path | Purpose |
|---|---|
| `predict.py` | Main Cosmos/LTX continuation and comparison pipeline |
| `preflight.py` | Checks environments, checkpoints, CUDA, media, and one inference pass |
| `generate_ltx.py` | Runs the standalone LTX-Video image-to-video pipeline |
| `evaluate.py` | Computes one-run metrics or summarises many runs |
| `cosmos_inference.py` | Cosmos prompt-inference wrapper used for this project |
| `setup.sh` | Downloads model checkpoints and creates the CUDA Python environments |
| `run_predict.sh` | UPPMAX Slurm entry point for one prediction |
| `run_eval.sh` | UPPMAX Slurm array entry point for paired-clips evaluation |
| `vjepa/` | V-JEPA 2 latent forecasting, decoders, and experiments |
| `vjepa/README.md` | Detailed V-JEPA 2 commands, findings, and limitations |

Generated videos and model checkpoints are not committed. They are created in
`outputs/` or `vjepa/results/` and ignored by Git.

## Requirements

### Cosmos and LTX pipeline

The provided scripts are designed for a Linux GPU host or UPPMAX. The setup
script requires:

- Bash and Git
- Git LFS
- Python 3.9 or newer for the setup bootstrap
- FFmpeg and FFprobe
- a CUDA-compatible GPU
- a Hugging Face account/token for gated `nvidia/Cosmos3-Edge` access

The setup script installs managed Python 3.13, Cosmos, LTX-Video, FFmpeg
support, and model weights. It intentionally uses the project directory for
Python environments and caches.

### V-JEPA 2 pipeline

The V-JEPA 2 scripts require Linux, Python, PyTorch, CUDA, and the packages in
`vjepa/requirements.txt`. A GPU is recommended. Decoder training and pretrained
model downloads require substantial disk space.

## Setup on UPPMAX

Run setup once after logging in. Replace the CUDA group and account with values
available to you.

```bash
bash setup.sh cu128-train
```

The setup script creates:

- `cosmos-framework/.venv` for Cosmos;
- `.venv-ltx` for LTX-Video;
- `.venv-setup` and cache directories;
- `checkpoints/Cosmos3-Edge`;
- `checkpoints/LTX-Video`.

Update `#SBATCH -A` in `run_predict.sh` and `run_eval.sh` to your own project
account before submitting jobs.

## Running the generative prediction

Place an input video at the project root or pass its path.

Predict with automatic contact-point selection and save into
`outputs/<video-name>/`:

```bash
python3 predict.py crash.mp4
```

Specify a known first-contact frame. Frame indices are zero-based:

```bash
python3 predict.py crash.mp4 --first-contact-frame 57
```

Predict after the end of a clip:

```bash
python3 predict.py crash.mp4 --after-end
```

Predict after the input and compare against a real continuation:

```bash
python3 predict.py input.mp4 --next expected_outcome.mp4 --seed 42
```

Use the Slurm wrapper instead:

```bash
sbatch run_predict.sh crash.mp4 --first-contact-frame 57
sbatch run_predict.sh crash.mp4 --after-end
```

Before a full production run, check setup and media handling:

```bash
python3 preflight.py crash.mp4
python3 preflight.py crash.mp4 --after-end
```

To exercise full CUDA and model loading:

```bash
python3 preflight.py crash.mp4 --full
```

## Running quantitative evaluation

Create paired input and expected-outcome files under `inputs/`:

```text
inputs/
  crash_before.mp4
  crash_after.mp4
  expected_outcome/
    crash_after.mp4
```

The filename before `before` or `after` must match. Submit the evaluation array:

```bash
sbatch run_eval.sh
SEEDS="42" sbatch run_eval.sh
```

Summarise completed seeds:

```bash
cosmos-framework/.venv/bin/python -I evaluate.py summarize outputs/eval
```

The summary is written to `outputs/eval/summary.csv`, `summary.md`, and
`lpips_over_time.png`.

## Running V-JEPA 2

Create and activate an environment in `vjepa/`, then install its dependencies:

```bash
cd vjepa
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place test videos under `vjepa/data/`.

Forecast past the end of a clip:

```bash
python forecast.py --video data/crash.mp4 \
  --stride 0.133 --n_ctx 16 --n_tgt 38 \
  --out results/forecast_5s
```

Compare a prediction with the real frames inside a clip:

```bash
python run_compare.py --video data/crash.mp4 \
  --start 5.25 --decoder_past_only \
  --out results/vitl_pastonly
```

Run latent-only analysis without training a pixel decoder:

```bash
python latent_analysis.py --video data/crash.mp4 \
  --end 15.35 --stride 0.133 --n_ctx 16 --n_tgt 38 \
  --test_end 10.3
```

Use `--tiny_random` with V-JEPA 2 scripts to test the pipeline without
downloading the pretrained encoder:

```bash
python forecast.py --video data/crash.mp4 --tiny_random --out results/smoke
```

See [`vjepa/README.md`](vjepa/README.md) for the experiment-specific setup,
official decoder instructions, Slurm jobs, and detailed findings.

## Troubleshooting

- Run `setup.sh` again if setup was interrupted; it reuses completed steps.
- Use `preflight.py` before submitting a full `predict.py` job.
- Verify that `--first-contact-frame` is within the video and has a preceding
  frame.
- For `--next`, the real outcome must begin immediately after the input clip.
- The default Slurm account, GPU, and wall time in the scripts are cluster-specific.
- Offline inference depends on checkpoints and caches prepared by `setup.sh`.
