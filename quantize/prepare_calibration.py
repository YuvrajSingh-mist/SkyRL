"""
Prepare calibration dataset for AWQ/GPTQ quantization of alphaXiv/filter models.

Mirrors the prompt format from examples/train/sft/sft_trainer.py exactly:
  - Same SYSTEM_PROMPT
  - Same JSON user message structure (query, paperTitle, paperAbstract, pageNum, page)
  - Appends the completion token so GPTQ can compute accurate Hessians

Output: saves a HuggingFace Dataset to disk at quantize/calibration_data/
"""

import argparse
import json
import os
import random

from datasets import Dataset, load_dataset
from huggingface_hub import login
from transformers import AutoTokenizer

# Authenticate if token is set
_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if _token:
    login(token=_token, add_to_git_credential=False)

# ── Exact system prompt from sft_trainer.py ───────────────────────────────────
SYSTEM_PROMPT = (
    "You will be given a query, the paper's title and abstract, and the text of one page of a PDF. "
    "Rate the page's relevance to the query on a scale from 0 (not relevant) to 9 (highly relevant)."
)


def build_chat_messages(example: dict) -> list[dict]:
    """Mirrors build_chat_messages() from sft_trainer.py exactly."""
    user_content = json.dumps(
        {
            "query": example["query"],
            "paperTitle": example["title"],
            "paperAbstract": example["abstract"],
            "pageNum": example["pageNumber"],
            "page": example["page"],
        },
        ensure_ascii=False,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def get_completion(example: dict) -> str:
    """
    Return the completion token to append for calibration.

    alphaXiv/page-labels `label` is a 1-10 relevance score (confirmed).
    filter-2b/4b models output model_label = max(0, min(9, raw_label - 1)).
    """
    return str(max(0, min(9, int(example["label"]) - 1)))


def build_calibration_dataset(
    model_id: str,
    num_samples: int = 1024,
    max_seq_length: int = 2048,
    seed: int = 42,
) -> Dataset:
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    print(f"Loading alphaXiv/page-labels train split ...")
    raw = load_dataset("alphaXiv/page-labels", split="train", token=hf_token)
    print(f"  Dataset columns: {raw.column_names}")
    print(f"  Total examples: {len(raw)}")

    # Shuffle deterministically
    raw = raw.shuffle(seed=seed)

    print(f"Loading tokenizer from {model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=hf_token)

    texts = []
    skipped = 0
    for example in raw:
        if len(texts) >= num_samples:
            break

        messages = build_chat_messages(example)
        completion = get_completion(example)

        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full_text = prompt_text + completion

        # Filter sequences that are too long
        tokens = tokenizer(full_text, add_special_tokens=False)
        if len(tokens["input_ids"]) > max_seq_length:
            skipped += 1
            continue

        texts.append(full_text)

    print(f"  Collected {len(texts)} calibration samples ({skipped} skipped — too long)")

    if len(texts) < num_samples:
        print(
            f"  WARNING: only {len(texts)} samples available (requested {num_samples}). "
            "Proceeding with what we have."
        )

    return Dataset.from_dict({"text": texts})


def main():
    parser = argparse.ArgumentParser(description="Prepare calibration dataset")
    parser.add_argument(
        "--model-id",
        default="alphaXiv/filter-2b",
        help="HuggingFace model ID (used to load the tokenizer for length filtering)",
    )
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default="quantize/calibration_data",
        help="Directory to save the HF Dataset",
    )
    args = parser.parse_args()

    ds = build_calibration_dataset(
        model_id=args.model_id,
        num_samples=args.num_samples,
        max_seq_length=args.max_seq_length,
        seed=args.seed,
    )

    print(f"Saving calibration dataset to {args.output_dir} ...")
    ds.save_to_disk(args.output_dir)
    print(f"Done. {len(ds)} samples saved.")
    print(f"Example (first 200 chars): {ds[0]['text'][:200]!r}")


if __name__ == "__main__":
    main()
