#!/usr/bin/env bash
# Orchestrator: setup → calibration → AWQ → GPTQ → AWQ+GPTQ → evaluate
#
# Run from the repo root:
#   bash quantize/run_all.sh
#
# To run only specific steps:
#   SKIP_SETUP=1 SKIP_CALIB=1 bash quantize/run_all.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV="$REPO_ROOT/quantize-env"
PYTHON="$VENV/bin/python"

cd "$REPO_ROOT"

# ── Step 0: Environment setup ─────────────────────────────────────────────────
if [[ "${SKIP_SETUP:-0}" == "0" ]]; then
    echo "=============================="
    echo "Step 0: Setting up environment"
    echo "=============================="
    bash quantize/setup_env.sh
fi

source "$VENV/bin/activate"

# ── Step 1: Calibration data ──────────────────────────────────────────────────
if [[ "${SKIP_CALIB:-0}" == "0" ]]; then
    echo ""
    echo "=============================="
    echo "Step 1: Preparing calibration data"
    echo "=============================="
    # Use filter-2b tokenizer (same chat template for both sizes)
    $PYTHON quantize/prepare_calibration.py \
        --model-id alphaXiv/filter-2b \
        --num-samples 1024 \
        --max-seq-length 2048 \
        --output-dir quantize/calibration_data
fi

# ── Step 2: AWQ quantization ──────────────────────────────────────────────────
if [[ "${SKIP_AWQ:-0}" == "0" ]]; then
    echo ""
    echo "=============================="
    echo "Step 2: AWQ int4 quantization"
    echo "=============================="
    $PYTHON quantize/quantize_awq.py --model-size both
fi

# ── Step 3: GPTQ quantization ─────────────────────────────────────────────────
if [[ "${SKIP_GPTQ:-0}" == "0" ]]; then
    echo ""
    echo "=============================="
    echo "Step 3: GPTQ int4 quantization"
    echo "=============================="
    $PYTHON quantize/quantize_gptq.py --model-size both
fi

# ── Step 4: AWQ+GPTQ combined ────────────────────────────────────────────────
if [[ "${SKIP_AWQGPTQ:-0}" == "0" ]]; then
    echo ""
    echo "=============================="
    echo "Step 4: AWQ+GPTQ int4 quantization (combined, best accuracy)"
    echo "=============================="
    $PYTHON quantize/quantize_awqgptq.py --model-size both
fi

# ── Step 5: Evaluate all variants ────────────────────────────────────────────
if [[ "${SKIP_EVAL:-0}" == "0" ]]; then
    echo ""
    echo "=============================="
    echo "Step 5: Evaluation (all 8 variants)"
    echo "=============================="
    # --skip-missing so partial runs still produce results for completed models
    $PYTHON quantize/evaluate.py \
        --models both \
        --batch-size "${EVAL_BATCH_SIZE:-8}" \
        --output quantize/EVAL.md \
        --skip-missing

    echo ""
    echo "Results:"
    cat quantize/EVAL.md
fi

echo ""
echo "=============================="
echo "Done. See quantize/EVAL.md for results."
echo "Target: F1@t>=7 >= 0.80 for all quantized variants."
echo ""
echo "To serve a quantized model with vllm (in vllm-serve-env):"
echo "  source vllm-serve-env/bin/activate"
echo "  vllm serve quantized_models/filter-2b-awqgptq-int4 --dtype bfloat16"
echo "=============================="
