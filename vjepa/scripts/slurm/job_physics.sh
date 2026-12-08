#!/bin/bash -l
#SBATCH -A uppmax2026-1-299
#SBATCH -J physics
#SBATCH -t 01:30:00
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH -o logs/%x_%j.out
#
# V-JEPA 2 forecast after the end of 4 short Physics-IQ-style clips (data/phys_0..3.mp4, 25 fps).
# context = last 16 frames (0.64 s), predict 24 frames (0.96 s) after the end.
# One decoder is trained on all 4 clips (first run) and reused for the others.

cd "$SLURM_SUBMIT_DIR"
module load Python/3.12.3-GCCcore-13.3.0
source venv/bin/activate
export HF_HOME=/proj/uppmax2026-1-299/$USER/hf_cache
export HF_HUB_OFFLINE=1
ARGS="--stride 0.04 --n_ctx 16 --n_tgt 24 --decoder_cache results/physics_decoder.pt"

python forecast.py --video data/phys_0.mp4 --decoder_videos data/phys_1.mp4 data/phys_2.mp4 data/phys_3.mp4 \
       --decoder_start_step 2 $ARGS --out results/phys_0
for i in 1 2 3; do
  python forecast.py --video data/phys_$i.mp4 $ARGS --out results/phys_$i
done
echo "ALL DONE"
