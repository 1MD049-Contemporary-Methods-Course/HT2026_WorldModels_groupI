#!/bin/bash
#SBATCH -A uppmax2026-1-299
#SBATCH -p haswell
#SBATCH --gpus=t4:1
#SBATCH -t 01:00:00
#SBATCH -J jepa_official
#SBATCH -o logs/official_%j.out
# V-JEPA 2 ViT-g + Meta's official decoder. Run the two downloads on the LOGIN node first (see README lines below).
cd "$SLURM_SUBMIT_DIR"
module load Python/3.12.3-GCCcore-13.3.0
source venv/bin/activate
export HF_HOME=/proj/uppmax2026-1-299/$USER/hf_cache
export HF_HUB_OFFLINE=1
DEC=ckpt/vjepa2_vitg_256_INet.pth.tar

# crash: 2 s of real context -> 5 s forecast
python forecast_official.py --video data/crash.mp4 --n_ctx 16 --n_tgt 40 --stride 0.125 \
    --decoder $DEC --out results/crash_official

# physics clips: same settings as before
for i in 0 1 2 3; do
  python forecast_official.py --video data/phys_$i.mp4 --n_ctx 16 --n_tgt 24 --stride 0.04 \
      --decoder $DEC --out results/phys_${i}_official
done
