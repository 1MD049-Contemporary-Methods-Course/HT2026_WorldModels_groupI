# Can V-JEPA 2 predict the future? Video forecasting in latent space

Part of a group project for *Contemporary Methods in Visual Data Processing* (Uppsala University, HT2026), comparing a **predictive** world model (V-JEPA 2) with **generative** video models (Cosmos, LTX-Video) on the same clips.

This repository contains the V-JEPA 2 part: forecasting future frames in latent space, visualising the predictions with a decoder, and measuring them directly in latent space.

## Setup

- **Model:** Meta's pretrained V-JEPA 2 ViT-L from Hugging Face (`facebook/vjepa2-vitl-fpc64-256`). The encoder and predictor are **frozen**, with no fine-tuning.
- **Forecast:** encode the context frames, then let the predictor fill in all future positions as mask tokens in **one forward pass** (no autoregressive rollout). Context plus prediction stays within the 64-frame clips the model was trained on.
- **Decoder:** V-JEPA 2 outputs latents, not pixels. To visualise them we train a small CNN decoder (16×16 tokens → 256×256 RGB, L1 + 0.5·LPIPS) on encoder latents **and** predictor outputs. The decoder is only for visualisation and is not part of V-JEPA.

| Experiment | Context | Predicted |
|---|---|---|
| Car crash (after the end of the clip) | 16 frames, last ~2 s, every 0.133 s | 38 frames, ~5 s |
| Physics clips (fixed camera) | 16 frames, 0.64 s | 24 frames, 0.96 s |

## Files

| File | What it does |
|---|---|
| `run_compare.py` | Main in-video experiment: predicts frames that exist in the video and compares with ground truth and a copy-last baseline (latent cosine, retrieval, infilling, PSNR/SSIM/LPIPS). `--decoder_past_only` trains the decoder only on frames before the target, to avoid leakage. |
| `forecast.py` | Forecasts beyond the end of a video. Outputs decoded, retrieval and copy-last videos. |
| `latent_decoder.py` | The CNN decoder and its training loop. |
| `diagnostics.py` | Car-region mask, nearest-neighbour retrieval scores and retrieval rendering (no decoder). |
| `latent_analysis.py` | Latent-space analysis without any decoder: change per step, change heatmaps, and prediction vs. real future with a copy-last baseline. |
| `official_decoder.py`, `forecast_official.py` | Test with Meta's pixel decoder for V-JEPA 2 ViT-g from [jepa-wms](https://github.com/facebookresearch/jepa-wms). |
| `scripts/clean_video.py` | Crops one column out of a result video into a clean, title-free mp4 for slides. |
| `scripts/make_page.py` | Minimal HTML page with result videos and frames. |
| `scripts/slurm/` | Slurm jobs used on UPPMAX (Pelle). Edit the `#SBATCH -A` account and paths for your cluster. |

## Usage

```bash
pip install -r requirements.txt

# 5 s forecast after the end of the crash clip
python forecast.py --video data/crash.mp4 --stride 0.133 --n_ctx 16 --n_tgt 38 --out results/forecast_5s

# in-video comparison with ground truth (decoder trained on the past only)
python run_compare.py --video data/crash.mp4 --start 5.25 --decoder_past_only --out results/vitl_pastonly

# latent-space analysis (no decoder): forecast after 15.35 s, test inside the video at 10.3 s
python latent_analysis.py --video data/crash.mp4 --end 15.35 --stride 0.133 --n_ctx 16 --n_tgt 38 --test_end 10.3
```

Videos, results and model weights are not included. Every script has `--tiny_random`, which runs the whole pipeline with a small random model for testing without downloading weights.

## Findings

- **Static content is preserved:** tables, backgrounds and the car stay in place.
- **Motion is not continued:** moving objects drift back or fade, and the crash itself is never predicted.
- **The prediction is averaged:** in latent space it beats the copy-last baseline at every step (cosine 0.58 vs 0.42 over 5 s, crash clip), but similarity drops over time. Meta's official decoder is also blurry on predicted latents, so the blur comes mainly from the predictor, not from our decoder.
- **Our interpretation:** the predictor gives one deterministic answer trained to minimise latent error, so under uncertainty it predicts something close to the average of possible futures. Generative models instead sample one sharp future, which may or may not be correct.

**Limitations:** no action conditioning; short context (64-frame clips); no ground truth after the end of a clip; our decoder only saw frames from before the impact, so it cannot draw a crashed car; the latent metric averages over all patches, so it cannot isolate the crash.

## Acknowledgements

- V-JEPA 2: Assran et al., *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*, 2025.
- `official_decoder.py` reimplements the decoder architecture from Meta's [jepa-wms](https://github.com/facebookresearch/jepa-wms) (CC BY-NC 4.0) to load its released checkpoint.
