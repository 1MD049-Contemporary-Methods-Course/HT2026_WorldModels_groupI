#!/bin/bash
#SBATCH -A uppmax2026-1-299   # change to your own project id (mandatory)
#SBATCH -J crash-predict
#SBATCH -t 2:00:00            # wall time
#SBATCH -p gpu
#SBATCH --gpus=l40s:1         # 48 GB; for an H100 instead: sbatch --gpus=h100:1 run_predict.sh ...
#SBATCH -c 8                  # cores
#SBATCH --mem-per-cpu=8G      # 64 GB RAM in total: LTX offloads model parts to CPU memory
#SBATCH -o slurm-%j.out
#
# Usage, from this directory, after running setup.sh once:
#   sbatch run_predict.sh                                   # uses crash.mp4
#   sbatch run_predict.sh my_clip.mp4 --first-contact-frame 57
set -eu
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export PATH="$PWD/.ffmpeg/bin:$PATH"

video=${1:-crash.mp4}
[ "$#" -gt 0 ] && shift

nvidia-smi
python3 preflight.py "$video" "$@"
python3 predict.py "$video" "$@"
