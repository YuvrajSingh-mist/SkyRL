#!/usr/bin/env bash
# Setup uv venv for quantization (llm-compressor + transformers 5.x for Qwen3.5)
# Separate from serving: vllm==0.17.1 must be installed in its own venv (see below)
#
# Usage: bash quantize/setup_env.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/../quantize-env"

echo "==> Creating uv venv at $VENV_DIR (Python 3.10)"
uv venv "$VENV_DIR" --python 3.10 || uv venv "$VENV_DIR" --python 3.10 --clear

echo "==> Activating venv"
source "$VENV_DIR/bin/activate"

# ── PyTorch (CUDA 12.1 wheel; change cu121 to cu118 if on older driver) ────────
echo "==> Installing torch >= 2.6.0 (CUDA 12.1)"
uv pip install "torch>=2.6.0" --index-url https://download.pytorch.org/whl/cu124

# ── transformers 5.x — REQUIRED for Qwen3.5 architecture (4.x will not work) ──
echo "==> Installing transformers >= 5.0.0"
uv pip install "transformers>=5.0.0"

# ── llm-compressor from main branch (Qwen3.5 confirmed in #2369, closed Mar 17 2026) ──
# v0.10.0.1 is latest PyPI stable but Qwen3.5 support is only on main until v0.11.0
echo "==> Installing llmcompressor from git main"
uv pip install "git+https://github.com/vllm-project/llm-compressor.git"

# ── compressed-tensors (needed for AWQ models) ────────────────────────────────
# NOTE: compressed-tensors pins transformers<5.0.0, so we reinstall from source after
echo "==> Installing compressed-tensors"
uv pip install compressed-tensors

# Re-install transformers from source to restore Qwen3.5 support after compressed-tensors downgrade
echo "==> Reinstalling transformers from source (compressed-tensors downgrades it)"
uv pip install --upgrade "git+https://github.com/huggingface/transformers.git"

# ── Supporting packages ────────────────────────────────────────────────────────
echo "==> Installing accelerate, datasets, etc."
uv pip install accelerate datasets tqdm huggingface_hub

echo ""
echo "==> Quantization env ready. Activate with:"
echo "    source $VENV_DIR/bin/activate"
echo ""
echo "==> Verify Qwen3.5 support:"
echo "    python -c \"import transformers; print(transformers.__version__)\""
echo "    python -c \"import llmcompressor; print(llmcompressor.__version__)\""

# ── vLLM serving env (separate to avoid dep conflicts) ─────────────────────────
echo ""
echo "==> To set up the serving venv (vllm 0.17.1, Qwen3.5 stable):"
echo "    uv venv $SCRIPT_DIR/../vllm-serve-env --python 3.10"
echo "    source $SCRIPT_DIR/../vllm-serve-env/bin/activate"
echo "    uv pip install 'vllm==0.17.1'"
echo "    # NOTE: avoid vllm 0.18.0 — Qwen3.5 regression (hangs in Docker)"
