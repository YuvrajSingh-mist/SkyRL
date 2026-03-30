"""
Combined AWQ + GPTQ int4 quantization for alphaXiv/filter-2b and filter-4b.

AWQ runs first (activation scale equalization), then GPTQ refines the rounded
weights using Hessian information — typically the best accuracy for <7B models.

Usage:
    python quantize/quantize_awqgptq.py [--model-size 2b|4b|both]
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
from llmcompressor.modifiers.awq import AWQModifier
from llmcompressor.modifiers.quantization import GPTQModifier

MODELS = {
    "2b": ("alphaXiv/filter-2b", "quantized_models/filter-2b-awqgptq-int4"),
    "4b": ("alphaXiv/filter-4b", "quantized_models/filter-4b-awqgptq-int4"),
}

CALIBRATION_DIR = "quantize/calibration_data"
NUM_CALIBRATION_SAMPLES = 1024
MAX_SEQ_LENGTH = 2048

def quantize_model(model_id: str, output_dir: str, calibration_dataset) -> None:
    print(f"\n{'='*60}")
    print(f"AWQ+GPTQ quantization: {model_id}")
    print(f"  Output: {output_dir}")
    print(f"  Recipe: AWQ(W4A16_ASYM) -> GPTQ(W4A16, actorder)")
    print(f"  Calibration samples: {len(calibration_dataset)}")
    print(f"{'='*60}\n")

    recipe = [
        AWQModifier(
            scheme="W4A16_ASYM",
            targets=["Linear"],
            ignore=["lm_head"],
        ),
        GPTQModifier(
            scheme="W4A16",
            targets="Linear",
            ignore=["lm_head"],
            dampening_frac=0.01,
            actorder=True,
        ),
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
    parser = argparse.ArgumentParser(description="AWQ+GPTQ combined int4 quantization")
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

    print("\nAWQ+GPTQ quantization complete.")


if __name__ == "__main__":
    main()
