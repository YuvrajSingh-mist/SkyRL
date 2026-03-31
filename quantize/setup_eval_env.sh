#!/usr/bin/env bash
# Setup venv for evaluate_skyrl.py (SkyRL FSDP/Ray evaluation)
# Requires Python 3.12 — uv will download it automatically if missing.
#
# Usage: bash quantize/setup_eval_env.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$SCRIPT_DIR/.."
VENV_DIR="$REPO_DIR/skyrl-env"

# ── Install uv if missing ─────────────────────────────────────────────────────
if ! command -v uv &>/dev/null; then
    echo "==> Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source "$HOME/.local/bin/env"
fi

# ── Python 3.12 (required by skyrl pyproject.toml) ───────────────────────────
echo "==> Ensuring Python 3.12 is available"
uv python install 3.12

# ── Create venv ───────────────────────────────────────────────────────────────
echo "==> Creating venv at $VENV_DIR (Python 3.12)"
uv venv "$VENV_DIR" --python 3.12

# ── Install skyrl[skyrl-train] in editable mode ───────────────────────────────
# skyrl-train pulls in: ray, torch, transformers, datasets, accelerate,
# omegaconf, hydra-core, jaxtyping, peft, loguru, tqdm, tensorboard, etc.
echo "==> Installing skyrl[skyrl-train] (editable)"
uv pip install -e "$REPO_DIR[skyrl-train]" --python "$VENV_DIR/bin/python"

echo ""
echo "==> Eval env ready. Activate with:"
echo "    source $VENV_DIR/bin/activate"
echo ""
echo "==> Run evaluation with:"
echo "    HF_TOKEN=hf_... NUM_GPUS=1 MODEL_PATH=alphaXiv/filter-4b MODEL_NAME=filter-4b \\"
echo "        $VENV_DIR/bin/python $SCRIPT_DIR/evaluate_skyrl.py"
