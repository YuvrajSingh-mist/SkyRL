"""
Evaluation script using SkyRL FSDP/Ray infrastructure (no training).

Loads a pre-trained model via the same Ray worker setup as sft_trainer.py
and runs the identical forward pass (dispatch.forward) to produce metrics
that are directly comparable to training-time validation.

Use this instead of evaluate.py when you need results consistent with
the sft_trainer validation loop.

Usage:
    MODEL_PATH=alphaXiv/filter-2b MODEL_NAME=filter-2b NUM_GPUS=2 \
        python quantize/evaluate_skyrl.py
"""

import json
import os
import random
from pathlib import Path

import ray
import torch
from datasets import load_dataset
from loguru import logger
from transformers import AutoTokenizer
from tqdm import tqdm

from ray.util.placement_group import placement_group

from skyrl.train.config import SkyRLTrainConfig
from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
from skyrl.backends.skyrl_train.workers.worker_dispatch import WorkerDispatch
from skyrl.backends.skyrl_train.workers.worker import PPORayActorGroup
from skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker import PolicyWorker
from skyrl.train.utils.utils import prepare_runtime_environment, validate_cfg, ResolvedPlacementGroup
from skyrl.train.utils import get_ray_pg_ready_with_timeout

SYSTEM_PROMPT = (
    "You will be given a query, the paper's title and abstract, and the text of one page of a PDF. "
    "Rate the page's relevance to the query on a scale from 0 (not relevant) to 9 (highly relevant)."
)

EVAL_MD_PATH = Path(__file__).parent / "EVAL_skyrl.md"
PREDICTIONS_DIR = Path(__file__).parent / "eval_predictions"
THRESHOLDS = (4, 5, 6, 7, 8, 9)
LABEL_THRESHOLD = 7


def get_eval_config(model_path: str) -> SkyRLTrainConfig:
    cfg = SkyRLTrainConfig()

    num_gpus = int(os.environ.get("NUM_GPUS", "1"))

    cfg.trainer.policy.model.path = model_path
    cfg.trainer.placement.policy_num_gpus_per_node = num_gpus
    cfg.trainer.placement.colocate_all = False
    cfg.trainer.placement.colocate_policy_ref = False
    cfg.trainer.algorithm.use_kl_loss = False
    cfg.trainer.algorithm.use_kl_in_reward = False
    cfg.trainer.policy.sequence_parallel_size = 1
    cfg.trainer.logger = "console"
    cfg.trainer.micro_train_batch_size_per_gpu = 64

    validate_cfg(cfg)
    return cfg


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
        return {
            "input_ids": [], "attention_mask": [], "num_actions": 0, "label": label,
            "query": example["query"], "title": example.get("title", ""),
            "page_num": example.get("pageNumber", -1), "_valid": False,
        }

    prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)
    prompt_len = len(prompt_tokens["input_ids"])
    full_len = len(full_tokens["input_ids"])
    num_actions = full_len - prompt_len

    if num_actions <= 0:
        return {
            "input_ids": [], "attention_mask": [], "num_actions": 0, "label": label,
            "query": example["query"], "title": example.get("title", ""),
            "page_num": example.get("pageNumber", -1), "_valid": False,
        }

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


def collate_sft_batch(examples: list, tokenizer) -> TrainingInputBatch:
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

    batch = TrainingInputBatch(
        {
            "sequences": torch.tensor(sequences, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "loss_mask": torch.tensor(loss_masks, dtype=torch.long),
        }
    )
    batch.metadata = {"response_length": max_num_actions}
    return batch


def run_validation(dispatch, val_tokenized, tokenizer, batch_size, num_eval_samples=10000, thresholds=THRESHOLDS, seed=42, jsonl_path=None):
    rng = random.Random(seed)
    sample = rng.sample(val_tokenized, min(num_eval_samples, len(val_tokenized)))

    # Token IDs for digit strings "0".."9"
    candidate_ids = [tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(10)]

    total_loss = 0.0
    num_batches = 0
    all_preds = []
    all_labels = []
    all_meta = []

    num_total_batches = (len(sample) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(sample), batch_size), total=num_total_batches, desc="Validation"):
        batch_examples = sample[i : i + batch_size]
        if not batch_examples:
            continue
        num_batches += 1

        batch = collate_sft_batch(batch_examples, tokenizer)
        batch.metadata["candidate_token_ids"] = candidate_ids

        output = dispatch.forward("policy", batch)
        logprobs = output["output"]

        preds = logprobs.argmax(dim=-1).tolist()
        if isinstance(preds, int):
            preds = [preds]

        labels_t = torch.tensor([ex["label"] for ex in batch_examples], dtype=torch.long)
        correct_logp = logprobs[torch.arange(len(labels_t)), labels_t]
        total_loss += (-correct_logp.mean()).item()

        all_preds.extend(preds)
        all_labels.extend(ex["label"] for ex in batch_examples)
        all_meta.extend(
            {"query": ex["query"], "title": ex["title"], "page_num": ex["page_num"]}
            for ex in batch_examples
        )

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
    model_path = os.environ.get("MODEL_PATH", "/workspace/filter-0.8b-W8A8")
    model_name = os.environ.get("MODEL_NAME", model_path)
    dataset_id = os.environ.get("DATASET_ID", "alphaXiv/page-labels")
    max_length = int(os.environ.get("MAX_LENGTH", "2048"))
    eval_batch_size = int(os.environ.get("EVAL_BATCH_SIZE", "64"))
    num_eval_samples = int(os.environ.get("NUM_EVAL_SAMPLES", "27100"))
    hf_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HF_ACCESS_TOKEN")
    )

    cfg = get_eval_config(model_path)

    # Initialize Ray directly so we can pass excludes and avoid uploading large model dirs.
    # (initialize_ray from skyrl doesn't support excludes and hits the 512MiB limit)
    from skyrl.backends.skyrl_train.utils.ppo_utils import sync_registries
    env_vars = prepare_runtime_environment(cfg)
    ray.init(
        runtime_env={
            "env_vars": env_vars,
            "excludes": ["quantized_models/", "quantize-env/", ".git/", "quantize/eval_predictions/", "*.safetensors", "*.bin", "*.pt"],
        },
        log_to_driver=True,
    )
    sync_registries()

    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"Loading validation dataset from {dataset_id}...")
    val_dataset = load_dataset(dataset_id, split="validation", token=hf_token)

    num_workers = min(os.cpu_count() or 1, 8)

    logger.info(f"Tokenizing validation dataset with {num_workers} workers...")
    val_mapped = val_dataset.map(
        lambda ex: tokenize_sft_example(ex, tokenizer, max_length),
        num_proc=num_workers,
        remove_columns=val_dataset.column_names,
        desc="Tokenizing validation",
    )
    val_mapped = val_mapped.filter(lambda ex: ex["_valid"], num_proc=num_workers)
    tokenized_val = [
        {
            "input_ids": ex["input_ids"], "attention_mask": ex["attention_mask"],
            "num_actions": ex["num_actions"], "label": ex["label"],
            "query": ex["query"], "title": ex["title"], "page_num": ex["page_num"],
        }
        for ex in val_mapped
    ]
    logger.info(f"Val: kept {len(tokenized_val)}/{len(val_dataset)} examples")

    logger.info(f"Initializing policy worker for {model_name}...")
    num_gpus = cfg.trainer.placement.policy_num_gpus_per_node
    raw_pg = placement_group([{"GPU": num_gpus, "CPU": num_gpus}], strategy="PACK")
    get_ray_pg_ready_with_timeout(raw_pg, timeout=30)
    pg = ResolvedPlacementGroup(raw_pg)

    actor_group = PPORayActorGroup(
        cfg.trainer,
        num_nodes=1,
        num_gpus_per_node=num_gpus,
        ray_actor_type=PolicyWorker,
        pg=pg,
        num_gpus_per_actor=0.75,
        colocate_all=False,
        sequence_parallel_size=cfg.trainer.policy.sequence_parallel_size,
    )
    ray.get(actor_group.async_init_model(model_path, freeze_vision_encoder=True))

    dispatch = WorkerDispatch(cfg, policy_actor_group=actor_group)

    with open(EVAL_MD_PATH, "a") as f:
        f.write("# Evaluation Results (SkyRL forward pass)\n\n")
        f.write(f"**Dataset:** {dataset_id} (validation split)\n\n")

    logger.info(f"Running evaluation for {model_name}...")
    val_metrics = run_validation(
        dispatch, tokenized_val, tokenizer, eval_batch_size,
        num_eval_samples=num_eval_samples,
        jsonl_path=PREDICTIONS_DIR / f"{model_name.replace('/', '_')}_skyrl.jsonl",
    )

    f1_summary = " ".join(f"f1@{t}={val_metrics[f't{t}/f1']:.3f}" for t in THRESHOLDS)
    logger.info(f"\n{model_name}: validation_loss={val_metrics['loss']:.4f}, {f1_summary}\n")

    write_eval_md(model_name, val_metrics)
    logger.info(f"Results written to {EVAL_MD_PATH}")

    ray.shutdown()


if __name__ == "__main__":
    main()
