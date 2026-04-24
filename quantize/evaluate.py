"""
Evaluation script for alphaXiv page-relevance classification models.

Evaluates multiple models (filter-2b, filter-4b, and AWQ quantized) to predict 
whether a PDF page is relevant to a user query.

Dataset: alphaXiv/page-labels (binary label: 1=relevant, 0=irrelevant)
"""

import json
import os
import random
from pathlib import Path

import torch
from datasets import load_dataset
from loguru import logger
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

SYSTEM_PROMPT = (
    "You will be given a query, the paper's title and abstract, and the text of one page of a PDF. "
    "Rate the page's relevance to the query on a scale from 0 (not relevant) to 9 (highly relevant)."
)

EVAL_MD_PATH = Path(__file__).parent / "EVAL_test2.md"
PREDICTIONS_DIR = Path(__file__).parent / "eval_predictions"
THRESHOLDS = (4, 5, 6, 7, 8, 9)
LABEL_THRESHOLD = 7


def build_chat_messages(example: dict) -> list[dict]:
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


def tokenize_sft_example(example: dict, tokenizer, max_length: int = 2048) -> dict:
    messages = build_chat_messages(example)
    label = max(0, min(9, example["label"] - 1))
    completion = str(label)

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_text = prompt_text + completion

    full_tokens = tokenizer(full_text, add_special_tokens=False)

    if len(full_tokens["input_ids"]) > max_length:
        return {"input_ids": [], "attention_mask": [], "num_actions": 0, "label": label,
                "query": example["query"], "title": example.get("title", ""), "page_num": example.get("pageNumber", -1),
                "_valid": False}

    prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)
    prompt_len = len(prompt_tokens["input_ids"])
    full_len = len(full_tokens["input_ids"])
    num_actions = full_len - prompt_len

    if num_actions <= 0:
        return {"input_ids": [], "attention_mask": [], "num_actions": 0, "label": label,
                "query": example["query"], "title": example.get("title", ""), "page_num": example.get("pageNumber", -1),
                "_valid": False}

    return {
        "input_ids": full_tokens["input_ids"],
        "attention_mask": full_tokens["attention_mask"],
        "num_actions": num_actions,
        "label": label,
        "query": example["query"],
        "title": example.get("title", ""),
        "page_num": example.get("pageNumber", -1),
        "_valid": True,
    }


def collate_sft_batch(examples: list, tokenizer) -> dict:
    max_len = max(len(ex["input_ids"]) for ex in examples)
    max_num_actions = max(ex["num_actions"] for ex in examples)

    sequences = []
    attention_masks = []
    loss_masks = []

    for ex in examples:
        pad_len = max_len - len(ex["input_ids"])
        sequences.append([tokenizer.pad_token_id] * pad_len + ex["input_ids"])
        attention_masks.append([0] * pad_len + ex["attention_mask"])
        action_pad = max_num_actions - ex["num_actions"]
        loss_masks.append([0] * action_pad + [1] * ex["num_actions"])

    batch = {
        "sequences": torch.tensor(sequences, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        "loss_mask": torch.tensor(loss_masks, dtype=torch.long),
        "candidate_token_ids": None,
    }
    batch["response_length"] = max_num_actions
    return batch


def run_validation(model, tokenizer, val_tokenized, batch_size, num_eval_samples=8000, thresholds=THRESHOLDS, seed=42, jsonl_path=None):
    rng = random.Random(seed)
    sample = rng.sample(val_tokenized, min(num_eval_samples, len(val_tokenized)))

    candidate_ids = [tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(10)]

    total_loss = 0.0
    num_batches = 0
    all_preds = []
    all_labels = []
    all_meta = []

    num_total_batches = (len(sample) + batch_size - 1) // batch_size
    device = next(model.parameters()).device
    
    for i in tqdm(range(0, len(sample), batch_size), total=num_total_batches, desc="Validation"):
        batch_examples = sample[i : i + batch_size]
        if not batch_examples:
            continue

        batch = collate_sft_batch(batch_examples, tokenizer)
        batch["candidate_token_ids"] = candidate_ids
        num_batches += 1

        # Move batch to device
        input_ids = batch["sequences"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        # Only keep the logits we actually need: the `num_actions+1` tail positions.
        # This avoids materialising the full [B, seq_len, vocab] tensor which can be
        # ~19 GB for Qwen's 151k vocab at batch=16, seq_len=2048.
        num_actions = batch["response_length"]
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                logits_to_keep=num_actions + 1,
            )
            # logits shape: [batch, num_actions+1, vocab]  (only the kept tail)
            logits = outputs.logits

        # The prediction position is the first of the kept tail (= -(num_actions+1) globally)
        last_token_logits = logits[:, 0, :]  # [batch_size, vocab_size]
        del logits
        
        # Get logprobs for candidate tokens
        log_probs = torch.log_softmax(last_token_logits, dim=-1)
        candidate_logprobs = log_probs[:, candidate_ids]  # [batch_size, 10]
        
        preds = candidate_logprobs.argmax(dim=-1).tolist()
        if isinstance(preds, int):
            preds = [preds]

        labels_t = torch.tensor([ex["label"] for ex in batch_examples], dtype=torch.long).to(device)
        correct_logp = candidate_logprobs[torch.arange(len(labels_t)), labels_t]
        total_loss += (-correct_logp.mean()).item()

        all_preds.extend(preds)
        all_labels.extend(ex["label"] for ex in batch_examples)
        all_meta.extend({"query": ex["query"], "title": ex["title"], "page_num": ex["page_num"]} for ex in batch_examples)

    avg_loss = total_loss / max(num_batches, 1)
    n = len(all_preds)
    avg_abs_dist = sum(abs(p - l) for p, l in zip(all_preds, all_labels)) / max(n, 1)

    logger.info(f"  avg_abs_distance={avg_abs_dist:.3f}")

    if jsonl_path is not None:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(jsonl_path, "w") as f:
            for pred, label, meta in zip(all_preds, all_labels, all_meta):
                f.write(json.dumps({
                    "pred": pred,
                    "label": label,
                    "bin_label": int(label >= LABEL_THRESHOLD),
                    "label_threshold": LABEL_THRESHOLD,
                    **meta,
                }, ensure_ascii=False) + "\n")
        logger.info(f"  Predictions written to {jsonl_path}")

    result = {"loss": avg_loss, "avg_abs_dist": avg_abs_dist}
    for t in thresholds:
        bin_preds = [int(p >= t) for p in all_preds]
        bin_labels = [int(l >= LABEL_THRESHOLD) for l in all_labels]
        tp = sum(p == 1 and g == 1 for p, g in zip(bin_preds, bin_labels))
        fp = sum(p == 1 and g == 0 for p, g in zip(bin_preds, bin_labels))
        fn = sum(p == 0 and g == 1 for p, g in zip(bin_preds, bin_labels))
        pct_pred_1 = sum(bin_preds) / n * 100 if n else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        result[f"t{t}/pct_pred_1"] = pct_pred_1
        result[f"t{t}/precision"] = precision
        result[f"t{t}/recall"] = recall
        result[f"t{t}/f1"] = f1

        logger.info(
            f"  threshold={t}  pred_1%={pct_pred_1:.1f}%  precision={precision:.3f}  recall={recall:.3f}  f1={f1:.3f}"
        )

    return result


def init_eval_md():
    with open(EVAL_MD_PATH, "a") as f:
        f.write("# Evaluation Results\n\n")
        f.write("**Dataset:** alphaXiv/page-labels (val split, 27100 samples)\n")
        f.write("**Models:** filter-2b, filter-4b, filter-2b-awq-int4, filter-4b-awq-int4\n\n")


def write_eval_md(model_name, metrics, thresholds=THRESHOLDS):
    with open(EVAL_MD_PATH, "a") as f:
        f.write(f"## Model: {model_name}\n\n")
        f.write("### Overall\n\n")
        f.write("| Loss | Avg Abs Dist |\n")
        f.write("|------|------|\n")
        f.write(f"| {metrics['loss']:.4f} | {metrics['avg_abs_dist']:.3f} |\n")
        f.write("\n")

        for t in thresholds:
            f.write(f"### Threshold {t}\n\n")
            f.write("| %Pred1 | Precision | Recall | F1 |\n")
            f.write("|--------|-----------|--------|------|\n")
            f.write(
                f"| {metrics[f't{t}/pct_pred_1']:.1f}% "
                f"| {metrics[f't{t}/precision']:.3f} | {metrics[f't{t}/recall']:.3f} | {metrics[f't{t}/f1']:.3f} |\n"
            )
            f.write("\n")


def main():
    dataset_id = os.environ.get("DATASET_ID", "alphaXiv/page-labels")
    max_length = int(os.environ.get("MAX_LENGTH", "2048"))
    batch_size = int(os.environ.get("BATCH_SIZE", "4"))  # keep small: logits tensor is [B, seq_len, vocab]
    hf_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HF_ACCESS_TOKEN")
    )
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    logger.info(f"Loading validation dataset from {dataset_id}...")
    validation_dataset = load_dataset(dataset_id, split="validation", token=hf_token)

    num_workers = min(os.cpu_count() or 1, 8)

    # Models to evaluate
    models_to_eval = [
        # ("alphaXiv/filter-4b", "filter-4b"),
        # ("alphaXiv/filter-2b", "filter-2b"),
        # ("alphaXiv/filter-2b-awq-int4", "filter-2b-awq-int4"),
        ("/workspace/SkyRL/quantize/filter-0.5b-W8A8", "filter-0.5b-W8A8"),
    ]

    init_eval_md()

    for model_path, model_name in models_to_eval:
        try:
            logger.info(f"\n{'='*60}")
            logger.info(f"Loading model: {model_name} from {model_path}")
            logger.info(f"{'='*60}")

            # Load tokenizer from the model itself so vocab sizes always match
            logger.info(f"Loading tokenizer from {model_path}...")
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            logger.info(f"Tokenizing validation dataset with {num_workers} workers...")
            validation_mapped = validation_dataset.map(
                lambda ex: tokenize_sft_example(ex, tokenizer, max_length),
                num_proc=num_workers,
                remove_columns=validation_dataset.column_names,
                desc=f"Tokenizing for {model_name}",
            )
            validation_mapped = validation_mapped.filter(lambda ex: ex["_valid"], num_proc=num_workers)
            tokenized_validation = [
                {"input_ids": ex["input_ids"], "attention_mask": ex["attention_mask"], "num_actions": ex["num_actions"],
                 "label": ex["label"], "query": ex["query"], "title": ex["title"], "page_num": ex["page_num"]}
                for ex in validation_mapped
            ]
            random.seed(42)
            random.shuffle(tokenized_validation)
            logger.info(f"Validation: kept {len(tokenized_validation)}/{len(validation_dataset)} examples")

            # Load models based on type
            if "awq" in model_name.lower():
                # AWQ quantized models already have quantization, load as-is
                logger.info(f"Loading pre-quantized AWQ model...")
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    device_map=device,
                    trust_remote_code=True,
                    attn_implementation="eager",
                )
            else:
                # Base models - use bfloat16 for memory efficiency
                logger.info(f"Loading base model bfloat16...")
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    dtype=torch.bfloat16,
                    device_map=device,
                    trust_remote_code=True,
                    attn_implementation="eager",
                )
            model.eval()

            logger.info(f"Running evaluation on {model_name}...")
            val_metrics = run_validation(model, tokenizer, tokenized_validation, batch_size, num_eval_samples=27100,
                                         jsonl_path=PREDICTIONS_DIR / f"{model_name}.jsonl")

            f1_summary = " ".join(f"f1@{t}={val_metrics[f't{t}/f1']:.3f}" for t in THRESHOLDS)
            logger.info(f"\n{model_name}: val_loss={val_metrics['loss']:.4f}, {f1_summary}\n")

            write_eval_md(model_name, val_metrics)
            logger.info(f"Results for {model_name} written to {EVAL_MD_PATH}")

            # Free up memory
            del model
            import gc
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}", exc_info=True)

    logger.info(f"\nEvaluation complete! Results written to {EVAL_MD_PATH}")


if __name__ == "__main__":
    main()