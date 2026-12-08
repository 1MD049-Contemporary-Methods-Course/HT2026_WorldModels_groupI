#!/bin/bash -l
#SBATCH -A uppmax2026-1-299
#SBATCH -J jepa_v10
#SBATCH -t 01:30:00
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH -o logs/%x_%j.out
#
# 1) run_compare v10: improved decoder (L1 + LPIPS), same setup as v9
# 2) run_compare v10 --decoder_past_only: decoder trained only on frames BEFORE the target (no leakage)
# 3) forecast.py: predict ~1 s AFTER the end of the video (same start as the Cosmos/LTX continuations)

cd "$SLURM_SUBMIT_DIR"
module load Python/3.12.3-GCCcore-13.3.0
source venv/bin/activate
export HF_HOME=/proj/uppmax2026-1-299/$USER/hf_cache
export HF_HUB_OFFLINE=1
VIDEO=${VIDEO:-data/crash.mp4}

echo "=============== 1) v10, improved decoder ==============="
python run_compare.py --video "$VIDEO" --start 5.25 --out results/vitl_start5.25

echo "=============== 2) v10, decoder trained on the past only ==============="
python run_compare.py --video "$VIDEO" --start 5.25 --decoder_past_only --out results/vitl_pastonly

echo "=============== 3) forecast beyond the end of the video ==============="
python forecast.py --video "$VIDEO" --out results/forecast ${GEN:+--gen $GEN}
echo "ALL DONE"
