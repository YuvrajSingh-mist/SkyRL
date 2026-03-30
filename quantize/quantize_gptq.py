"""
GPTQ int4 quantization for alphaXiv/filter-2b and filter-4b (Qwen3.5-based).

Scheme: W4A16 — weight-only int4, activations remain bfloat16.
  - actorder=True: weight activation ordering for best accuracy on small models.
  - dampening_frac=0.01: low dampening preserves Hessian accuracy.
  - lm_head excluded: preserves the 1-9 score token distribution exactly.

Usage:
    python quantize/quantize_gptq.py [--model-size 2b|4b|both]
"""

import argparse
import os

from datasets import load_from_disk
from huggingface_hub import login as _hf_login
from transformers import AutoModelForCausalLM, AutoTokenizer

_hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if _hf_token:
    _hf_login(token=_hf_token, add_to_git_credential=False)

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

MODELS = {
    "2b": ("alphaXiv/filter-2b", "quantized_models/filter-2b-gptq-int4"),
    "4b": ("alphaXiv/filter-4b", "quantized_models/filter-4b-gptq-int4"),
}

CALIBRATION_DIR = "quantize/calibration_data"
NUM_CALIBRATION_SAMPLES = 1024
MAX_SEQ_LENGTH = 2048

def quantize_model(model_id: str, output_dir: str, calibration_dataset) -> None:
    print(f"\n{'='*60}")
    print(f"GPTQ quantization: {model_id}")
    print(f"  Output: {output_dir}")
    print(f"  Scheme: W4A16, actorder=True, dampening=0.01, ignore lm_head")
    print(f"  Calibration samples: {len(calibration_dataset)}")
    print(f"{'='*60}\n")

    recipe = [
        GPTQModifier(
            scheme="W4A16",
            targets="Linear",
            ignore=["lm_head"],
            dampening_frac=0.01,
            actorder=True,
        )
    ]

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto", torch_dtype="auto", token=hf_token
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=hf_token)

    oneshot(
        processor=tokenizer,
        model=model,
        dataset=calibration_dataset,
        recipe=recipe,
        max_seq_length=MAX_SEQ_LENGTH,
        num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    )

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir, save_compressed=True)
    tokenizer.save_pretrained(output_dir)
    print(f"\nSaved quantized model to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="GPTQ int4 quantization")
    parser.add_argument("--model-size", choices=["2b", "4b", "both"], default="both")
    parser.add_argument("--calibration-dir", default=CALIBRATION_DIR)
    args = parser.parse_args()

    print(f"Loading calibration dataset from {args.calibration_dir} ...")
    calibration_dataset = load_from_disk(args.calibration_dir)
    print(f"  {len(calibration_dataset)} samples loaded")

    sizes = ["2b", "4b"] if args.model_size == "both" else [args.model_size]
    for size in sizes:
        model_id, output_dir = MODELS[size]
        quantize_model(model_id, output_dir, calibration_dataset)

    print("\nGPTQ quantization complete.")


if __name__ == "__main__":
    main()
