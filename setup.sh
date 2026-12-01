#!/usr/bin/env bash
# Install model environments and download checkpoints next to this script.
# Run once on a login node (it needs internet), before submitting run_predict.sh.
# Safe to re-run: finished steps are reused.
set -eu
cd "$(dirname "$0")"

if [ "$#" -ne 1 ]; then
    echo "Usage: bash setup.sh CUDA_GROUP (for example, cu128-train)" >&2
    exit 1
fi
cuda_group=$1

# FFmpeg is bundled in .ffmpeg; the cluster has none on PATH.
export PATH="$PWD/.ffmpeg/bin:$PATH"
for command in python3 git git-lfs ffmpeg ffprobe; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "Required command is missing: $command" >&2
        exit 1
    fi
done

export TMPDIR="$PWD/tmp"
export XDG_CACHE_HOME="$PWD/cache"
export UV_CACHE_DIR="$PWD/cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/cache/uv-python"
export UV_PYTHON_BIN_DIR="$PWD/bin"
export UV_PYTHON_PREFERENCE=only-managed
export UV_PROJECT_ENVIRONMENT="$PWD/cosmos-framework/.venv"
export PIP_NO_CACHE_DIR=1
export HF_HOME="$PWD/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_TOKEN_PATH="$HF_HOME/token"
mkdir -p "$TMPDIR"

if [ ! -d cosmos-framework ]; then
    git clone --depth 1 https://github.com/NVIDIA/cosmos-framework.git cosmos-framework
fi

# The system Python is too old (3.9), so only uv itself is installed with it.
# uv then provides Python 3.13, which cosmos-framework requires, for every environment.
python_version=3.13
uv_version=$(sed -n 's/^required-version *= *"\(.*\)"/\1/p' cosmos-framework/pyproject.toml)
if [ ! -x .venv-uv/bin/uv ] || ! .venv-uv/bin/uv --version >/dev/null 2>&1; then
    rm -rf .venv-uv
    python3 -m venv .venv-uv
fi
.venv-uv/bin/pip install --quiet "uv$uv_version"
uv="$PWD/.venv-uv/bin/uv"
"$uv" python install "$python_version"

# Rebuild an environment whose interpreter does not run or is not Python 3.13.
fresh_venv() {
    if ! "$1/bin/python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 13))' 2>/dev/null; then
        rm -rf "$1"
        "$uv" venv --python "$python_version" "$1"
    fi
}

fresh_venv .venv-setup
setup_python="$PWD/.venv-setup/bin/python"
"$uv" pip install --python "$setup_python" -r requirements.txt

"$uv" sync --no-cache --directory cosmos-framework --all-extras --group "$cuda_group"

# At run time Cosmos looks up the Wan2.2 VAE through `uv run hf download`, in the
# Hugging Face CLI environment named below. GPU jobs run offline, so build that
# environment and fetch the file now, through the same code path.
export IMAGINAIRE_HF_CLI_ENVIRONMENT="$PWD/.venv-hfcli"
PATH="$PWD/.venv-uv/bin:$PATH" cosmos-framework/.venv/bin/python -c '
from cosmos_framework.inference.common.checkpoints import register_checkpoints
register_checkpoints()
from cosmos_framework.utils.checkpoint_db import download_checkpoint_v2
print(download_checkpoint_v2("pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth"))
'

fresh_venv .venv-ltx
ltx_python="$PWD/.venv-ltx/bin/python"
# Use CUDA 12.8 PyTorch wheels for the standalone LTX environment.
"$uv" pip install --python "$ltx_python" --only-binary :all: \
    --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.1'
"$uv" pip install --python "$ltx_python" --only-binary :all: \
    'diffusers==0.35.2' 'transformers>=4.57,<5' accelerate sentencepiece ftfy imageio imageio-ffmpeg

# Cosmos3-Edge is gated: log in only if no token is stored yet.
if ! "$setup_python" -c 'import sys; from huggingface_hub import get_token; sys.exit(get_token() is None)'; then
    "$setup_python" -c 'from huggingface_hub import login; login()'
fi
"$setup_python" - <<'PY'
import os
from pathlib import Path

from huggingface_hub import snapshot_download

checkpoints = Path("checkpoints")
checkpoints.mkdir(exist_ok=True)
models = {
    "nvidia/Cosmos3-Edge": None,
    # The LTX repository also contains standalone weights for other variants.
    "Lightricks/LTX-Video": [
        "model_index.json", "scheduler/*", "text_encoder/*",
        "tokenizer/*", "transformer/*", "vae/*",
    ],
}
for repo_id, allow_patterns in models.items():
    snapshot = snapshot_download(repo_id, allow_patterns=allow_patterns)
    checkpoint = checkpoints / repo_id.split("/")[-1]
    # Relative links keep working wherever the project directory is mounted.
    target = os.path.relpath(snapshot, checkpoints)
    if checkpoint.is_symlink() and os.readlink(checkpoint) != target:
        checkpoint.unlink()
    if not checkpoint.exists():
        checkpoint.symlink_to(target, target_is_directory=True)
    print(f"{checkpoint} -> {target}")
PY
echo "Setup finished."
