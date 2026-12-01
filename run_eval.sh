#!/bin/bash
#SBATCH -A uppmax2026-1-299   # change to your own project id (mandatory)
#SBATCH -J crash-eval
#SBATCH -t 3:00:00            # one array task = one clip, all seeds (about 12 min per seed)
#SBATCH -p gpu
#SBATCH --gpus=l40s:1
#SBATCH -c 8
#SBATCH --mem-per-cpu=8G
#SBATCH --array=0-3           # one task per video in inputs/; adjust if you add clips
#SBATCH -o slurm-eval-%A_%a.out
#
# Predicts what happens after each video in inputs/ and scores it against the real
# outcome in inputs/expected_outcome/. "X-before.mp4" pairs with "X-after.mp4"
# (spaces, dashes or underscores before "before"/"after" are ignored).
#
# Usage, from this directory, after running setup.sh once:
#   sbatch run_eval.sh                         # seeds 42 43 44
#   SEEDS="42" sbatch run_eval.sh              # a single quick pass
# When every task has finished:
#   cosmos-framework/.venv/bin/python -I evaluate.py summarize outputs/eval
#
# Results: outputs/eval/<clip>/seed-<n>/ holds comparison.mp4, continuation.mp4,
# cosmos.mp4, ltx.mp4, metrics.json and metrics_per_frame.csv. A seed that
# already has metrics.json is skipped, so resubmitting resumes.
set -eu
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export PATH="$PWD/.ffmpeg/bin:$PATH"
seeds=${SEEDS:-42 43 44}
task=${SLURM_ARRAY_TASK_ID:-0}

clip_name() { basename "$1" .mp4 | sed -E 's/[ _-]*(before|after)$//I'; }

mapfile -t videos < <(find inputs -maxdepth 1 -type f -name '*.mp4' | sort)
if [ "$task" -ge "${#videos[@]}" ]; then
    echo "No video for array task $task: inputs/ has ${#videos[@]}." >&2
    exit 1
fi
before=${videos[$task]}
name=$(clip_name "$before")
after=""
for candidate in inputs/expected_outcome/*.mp4; do
    if [ "$(clip_name "$candidate")" = "$name" ]; then
        after=$candidate
    fi
done
if [ -z "$after" ]; then
    echo "No real outcome for '$before' in inputs/expected_outcome/." >&2
    exit 1
fi
echo "Clip: $name"
echo "Input: $before"
echo "Real outcome: $after"

nvidia-smi
python3 preflight.py "$before" --after-end
for seed in $seeds; do
    out="outputs/eval/$name/seed-$seed"
    if [ -f "$out/metrics.json" ]; then
        echo "Seed $seed already done: $out"
        continue
    fi
    echo "=== Seed $seed"
    python3 predict.py "$before" --next "$after" --seed "$seed" --output-dir "$out"
done
