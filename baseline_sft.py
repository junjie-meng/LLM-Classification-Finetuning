"""
Full-parameter SFT for Kaggle LLM Classification Finetuning.

This trains Qwen3-4B as a paired 3-class sequence classifier:
  0: winner_model_a
  1: winner_model_b
  2: winner_tie

The old LoRA score-model baseline trained only on non-ties and then invented a tie
probability at inference. This script trains directly on the competition target and
uses batched DDP-friendly training/inference.
"""

import argparse
import gc
import json
import math
import os
import shutil
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_cosine_schedule_with_warmup,
)
from transformers.trainer_pt_utils import LengthGroupedSampler


LABEL_COLUMNS = ["winner_model_a", "winner_model_b", "winner_tie"]
ID2LABEL = {0: "winner_model_a", 1: "winner_model_b", 2: "winner_tie"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}
SCRIPT_VERSION = "sft_3class_full_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/proj-tango-pvc/users/liujun/mengjunjie/model/Qwen3-4b")
    parser.add_argument("--data-dir", default="/proj-tango-pvc/users/liujun/mengjunjie/kaggle_data")
    parser.add_argument("--output-dir", default="/proj-tango-pvc/users/liujun/mengjunjie/kaggle_data/baseline_output_sft_3class")
    parser.add_argument("--run-name", default=None)

    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.02)

    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument("--pad-to-multiple-of", type=int, default=8)
    parser.add_argument("--no-group-by-length", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")

    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--inference-only", action="store_true")
    return parser.parse_args()


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value)


def parse_json_array(value: Any) -> list[str]:
    if isinstance(value, list):
        return [safe_text(v) for v in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [safe_text(v) for v in parsed]
            return [safe_text(parsed)]
        except json.JSONDecodeError:
            return [value]
    return [safe_text(value)]


def format_prompt(prompt_items: list[str]) -> str:
    if not prompt_items:
        return "User turn 1:\n"
    return "\n\n".join(f"User turn {i + 1}:\n{safe_text(text)}" for i, text in enumerate(prompt_items))


def format_response(name: str, response_items: list[str]) -> str:
    if not response_items:
        return f"{name} turn 1:\n"
    return "\n\n".join(f"{name} turn {i + 1}:\n{safe_text(text)}" for i, text in enumerate(response_items))


def truncate_middle(input_ids: list[int], cap: int, marker_ids: list[int]) -> list[int]:
    if cap <= 0:
        return []
    if len(input_ids) <= cap:
        return input_ids
    if cap <= len(marker_ids) + 8:
        return input_ids[:cap]

    content_cap = cap - len(marker_ids)
    head = max(1, int(content_cap * 0.65))
    tail = max(1, content_cap - head)
    return input_ids[:head] + marker_ids + input_ids[-tail:]


def allocate_token_budget(lengths: list[int], total: int) -> list[int]:
    if total <= 0:
        return [0 for _ in lengths]

    weights = [0.25, 0.375, 0.375]
    caps = [min(length, max(1, int(total * weight))) for length, weight in zip(lengths, weights)]

    while sum(caps) > total:
        largest = max(range(len(caps)), key=lambda i: caps[i])
        caps[largest] -= 1

    unused = total - sum(caps)
    while unused > 0:
        candidates = [i for i, (length, cap) in enumerate(zip(lengths, caps)) if cap < length]
        if not candidates:
            break
        target = max(candidates, key=lambda i: lengths[i] - caps[i])
        caps[target] += 1
        unused -= 1
    return caps


@dataclass
class PairEncoder:
    tokenizer: Any
    max_length: int

    def __post_init__(self) -> None:
        self.prefix_ids = self.tokenizer(
            "Task: predict the human preference for two assistant responses.\n"
            "Return one of three classes: response A wins, response B wins, or tie.\n\n",
            add_special_tokens=False,
        )["input_ids"]
        self.prompt_header_ids = self.tokenizer("<prompt>\n", add_special_tokens=False)["input_ids"]
        self.a_header_ids = self.tokenizer("\n\n<response_a>\n", add_special_tokens=False)["input_ids"]
        self.b_header_ids = self.tokenizer("\n\n<response_b>\n", add_special_tokens=False)["input_ids"]
        self.suffix_ids = self.tokenizer("\n\n<judge> Preferred response:", add_special_tokens=False)["input_ids"]
        self.trunc_marker_ids = self.tokenizer("\n...\n", add_special_tokens=False)["input_ids"]
        self.eos_ids = [self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id is not None else []

    def encode(self, prompt_value: Any, response_a_value: Any, response_b_value: Any) -> dict[str, list[int]]:
        prompt = format_prompt(parse_json_array(prompt_value))
        response_a = format_response("Response A", parse_json_array(response_a_value))
        response_b = format_response("Response B", parse_json_array(response_b_value))

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        a_ids = self.tokenizer(response_a, add_special_tokens=False)["input_ids"]
        b_ids = self.tokenizer(response_b, add_special_tokens=False)["input_ids"]

        fixed_len = (
            len(self.prefix_ids)
            + len(self.prompt_header_ids)
            + len(self.a_header_ids)
            + len(self.b_header_ids)
            + len(self.suffix_ids)
            + len(self.eos_ids)
        )
        available = self.max_length - fixed_len
        if available <= 0:
            text = f"{prompt}\n\n{response_a}\n\n{response_b}\n\nPreferred response:"
            encoded = self.tokenizer(text, truncation=True, max_length=self.max_length, add_special_tokens=True)
            return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}

        prompt_cap, a_cap, b_cap = allocate_token_budget([len(prompt_ids), len(a_ids), len(b_ids)], available)
        input_ids = (
            self.prefix_ids
            + self.prompt_header_ids
            + truncate_middle(prompt_ids, prompt_cap, self.trunc_marker_ids)
            + self.a_header_ids
            + truncate_middle(a_ids, a_cap, self.trunc_marker_ids)
            + self.b_header_ids
            + truncate_middle(b_ids, b_cap, self.trunc_marker_ids)
            + self.suffix_ids
            + self.eos_ids
        )
        input_ids = input_ids[: self.max_length]
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}


class PreferenceDataset(Dataset):
    def __init__(self, examples: list[dict[str, Any]]):
        self.examples = examples
        self.lengths = [len(example["input_ids"]) for example in examples]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.examples[idx]


def stratified_indices(labels: np.ndarray, val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts, val_parts = [], []
    for label in sorted(np.unique(labels)):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_ratio)))
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])
    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def limit_indices(indices: np.ndarray, labels: np.ndarray, max_samples: int | None, seed: int) -> np.ndarray:
    if max_samples is None or len(indices) <= max_samples:
        return indices
    rng = np.random.default_rng(seed)
    selected = []
    per_label = max(1, max_samples // len(np.unique(labels)))
    for label in sorted(np.unique(labels)):
        label_idx = indices[labels[indices] == label]
        rng.shuffle(label_idx)
        selected.append(label_idx[:per_label])
    selected_idx = np.concatenate(selected)
    if len(selected_idx) < max_samples:
        rest = np.setdiff1d(indices, selected_idx, assume_unique=False)
        rng.shuffle(rest)
        selected_idx = np.concatenate([selected_idx, rest[: max_samples - len(selected_idx)]])
    rng.shuffle(selected_idx)
    return selected_idx[:max_samples]


def build_train_examples(
    df: pd.DataFrame,
    indices: np.ndarray,
    labels: np.ndarray,
    encoder: PairEncoder,
    accelerator: Accelerator,
    desc: str,
) -> list[dict[str, Any]]:
    examples = []
    iterator = tqdm(indices, desc=desc, disable=not accelerator.is_local_main_process)
    for idx in iterator:
        row = df.iloc[int(idx)]
        encoded = encoder.encode(row["prompt"], row["response_a"], row["response_b"])
        encoded["labels"] = int(labels[int(idx)])
        examples.append(encoded)
    return examples


def build_test_examples(df: pd.DataFrame, encoder: PairEncoder, accelerator: Accelerator) -> list[dict[str, Any]]:
    examples = []
    iterator = tqdm(range(len(df)), desc="Tokenizing test", disable=not accelerator.is_local_main_process)
    for row_idx in iterator:
        row = df.iloc[row_idx]
        encoded = encoder.encode(row["prompt"], row["response_a"], row["response_b"])
        encoded["row_idx"] = int(row_idx)
        examples.append(encoded)
    return examples


def load_or_build_cache(
    args: argparse.Namespace,
    train_df: pd.DataFrame,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    encoder: PairEncoder,
    accelerator: Accelerator,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cache_dir = os.path.join("/tmp", "kaggle_llm_cls_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_key = (
        f"{SCRIPT_VERSION}_max{args.max_length}_seed{args.seed}_"
        f"train{len(train_idx)}_val{len(val_idx)}_rank0.pt"
    )
    cache_path = os.path.join(cache_dir, cache_key)

    if accelerator.is_main_process and not os.path.exists(cache_path):
        train_examples = build_train_examples(train_df, train_idx, labels, encoder, accelerator, "Tokenizing train")
        val_examples = build_train_examples(train_df, val_idx, labels, encoder, accelerator, "Tokenizing val")
        torch.save({"train": train_examples, "val": val_examples}, cache_path)
        accelerator.print(f"Saved tokenized cache: {cache_path}")

    accelerator.wait_for_everyone()
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    return payload["train"], payload["val"]


def make_model(model_path: str, num_labels: int, pad_token_id: int, attn_implementation: str):
    kwargs = {
        "num_labels": num_labels,
        "torch_dtype": torch.bfloat16,
        "id2label": ID2LABEL,
        "label2id": LABEL2ID,
        "trust_remote_code": True,
    }
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    try:
        model = AutoModelForSequenceClassification.from_pretrained(model_path, **kwargs)
    except Exception as exc:
        if attn_implementation == "flash_attention_2":
            print(f"flash_attention_2 load failed, falling back to sdpa: {exc}")
            kwargs["attn_implementation"] = "sdpa"
            model = AutoModelForSequenceClassification.from_pretrained(model_path, **kwargs)
        else:
            raise
    model.config.pad_token_id = pad_token_id
    model.config.use_cache = False
    return model


def make_optimizer(model: torch.nn.Module, learning_rate: float, weight_decay: float) -> torch.optim.Optimizer:
    no_decay_terms = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(term in name for term in no_decay_terms):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer_grouped_parameters = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    kwargs = {"lr": learning_rate, "betas": (0.9, 0.95), "eps": 1e-8}
    if torch.cuda.is_available():
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(optimizer_grouped_parameters, **kwargs)
    except TypeError:
        kwargs.pop("fused", None)
        return torch.optim.AdamW(optimizer_grouped_parameters, **kwargs)


def append_jsonl(path: str, payload: dict[str, Any], accelerator: Accelerator) -> None:
    if not accelerator.is_main_process:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=True) + "\n")


def evaluate(model: torch.nn.Module, val_loader: DataLoader, accelerator: Accelerator) -> dict[str, float]:
    model.eval()
    all_probs, all_labels, all_losses = [], [], []
    for batch in tqdm(val_loader, desc="Val", disable=not accelerator.is_local_main_process):
        labels = batch.pop("labels")
        with torch.no_grad():
            logits = model(**batch).logits.float()
            losses = F.cross_entropy(logits, labels, reduction="none")
            probs = F.softmax(logits, dim=-1)

        all_probs.append(accelerator.gather_for_metrics(probs).cpu())
        all_labels.append(accelerator.gather_for_metrics(labels).cpu())
        all_losses.append(accelerator.gather_for_metrics(losses).cpu())

    probs_np = torch.cat(all_probs).numpy()
    labels_np = torch.cat(all_labels).numpy()
    losses_np = torch.cat(all_losses).numpy()
    eps = 1e-7
    clipped = np.clip(probs_np, eps, 1.0 - eps)
    logloss = -np.log(clipped[np.arange(len(labels_np)), labels_np]).mean()
    acc = (probs_np.argmax(axis=1) == labels_np).mean()
    return {
        "val_loss": float(losses_np.mean()),
        "val_logloss": float(logloss),
        "val_acc": float(acc),
    }


def save_full_model(
    args: argparse.Namespace,
    accelerator: Accelerator,
    model: torch.nn.Module,
    tokenizer: Any,
    save_dir: str,
) -> None:
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        if os.path.isdir(save_dir):
            shutil.rmtree(save_dir)
        os.makedirs(save_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    unwrapped = accelerator.unwrap_model(model)
    state_dict = accelerator.get_state_dict(model)
    unwrapped.save_pretrained(
        save_dir,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
        state_dict=state_dict,
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )
    if accelerator.is_main_process:
        tokenizer.save_pretrained(save_dir)
    accelerator.wait_for_everyone()


def train(args: argparse.Namespace, accelerator: Accelerator, tokenizer: Any) -> str:
    train_csv = os.path.join(args.data_dir, "train.csv")
    train_df = pd.read_csv(train_csv)
    labels = train_df[LABEL_COLUMNS].values.argmax(axis=1).astype(np.int64)
    train_idx, val_idx = stratified_indices(labels, args.val_ratio, args.seed)
    train_idx = limit_indices(train_idx, labels, args.max_train_samples, args.seed + 1)
    val_idx = limit_indices(val_idx, labels, args.max_val_samples, args.seed + 2)

    accelerator.print(f"Raw train samples: {len(train_df)}")
    accelerator.print(f"Label counts: {dict(zip(LABEL_COLUMNS, train_df[LABEL_COLUMNS].sum().astype(int).tolist()))}")
    accelerator.print(f"Train/val split: {len(train_idx)} / {len(val_idx)}")

    encoder = PairEncoder(tokenizer=tokenizer, max_length=args.max_length)
    train_examples, val_examples = load_or_build_cache(args, train_df, labels, train_idx, val_idx, encoder, accelerator)
    train_dataset = PreferenceDataset(train_examples)
    val_dataset = PreferenceDataset(val_examples)

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=args.pad_to_multiple_of,
        return_tensors="pt",
    )

    sampler = None
    shuffle = True
    if not args.no_group_by_length:
        sampler = LengthGroupedSampler(
            batch_size=args.per_device_train_batch_size,
            dataset=train_dataset,
            lengths=train_dataset.lengths,
        )
        shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=shuffle,
        sampler=sampler,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.per_device_eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    model = make_model(args.model_path, len(LABEL_COLUMNS), tokenizer.pad_token_id, args.attn_implementation)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    accelerator.print(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    optimizer = make_optimizer(model, args.learning_rate, args.weight_decay)
    model, optimizer, train_loader, val_loader = accelerator.prepare(model, optimizer, train_loader, val_loader)

    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    total_train_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_train_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_train_steps)
    scheduler = accelerator.prepare(scheduler)

    metrics_path = os.path.join(args.output_dir, "training_metrics.jsonl")
    append_jsonl(
        metrics_path,
        {
            "event": "config",
            "script_version": SCRIPT_VERSION,
            "args": vars(args),
            "num_processes": accelerator.num_processes,
            "global_train_batch_size": (
                args.per_device_train_batch_size
                * accelerator.num_processes
                * args.gradient_accumulation_steps
            ),
        },
        accelerator,
    )

    best_logloss = float("inf")
    best_dir = os.path.join(args.output_dir, "best_model")
    global_step = 0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        seen_batches = 0
        progress = tqdm(train_loader, desc=f"Train epoch {epoch + 1}/{args.epochs}", disable=not accelerator.is_local_main_process)
        for batch in progress:
            labels = batch.pop("labels")
            with accelerator.accumulate(model):
                logits = model(**batch).logits.float()
                loss = F.cross_entropy(logits, labels, label_smoothing=args.label_smoothing)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            total_loss += loss.detach().float().item()
            seen_batches += 1
            if accelerator.sync_gradients:
                global_step += 1
            if accelerator.is_local_main_process:
                progress.set_postfix(loss=f"{loss.detach().float().item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        train_loss_tensor = torch.tensor(total_loss / max(1, seen_batches), device=accelerator.device)
        avg_train_loss = accelerator.gather(train_loss_tensor).mean().item()
        val_metrics = evaluate(model, val_loader, accelerator)
        val_metrics.update({"event": "epoch", "epoch": epoch + 1, "global_step": global_step, "train_loss": avg_train_loss})
        append_jsonl(metrics_path, val_metrics, accelerator)

        accelerator.print(
            f"Epoch {epoch + 1}: train_loss={avg_train_loss:.4f} "
            f"val_loss={val_metrics['val_loss']:.4f} "
            f"val_logloss={val_metrics['val_logloss']:.4f} "
            f"val_acc={val_metrics['val_acc']:.4f}"
        )

        if val_metrics["val_logloss"] < best_logloss:
            best_logloss = val_metrics["val_logloss"]
            save_full_model(args, accelerator, model, tokenizer, best_dir)
            accelerator.print(f"Saved best full SFT model to {best_dir} (val_logloss={best_logloss:.4f})")

    accelerator.print(f"Best validation logloss: {best_logloss:.4f}")
    return best_dir


def run_inference(args: argparse.Namespace, accelerator: Accelerator, tokenizer: Any, model_dir: str) -> None:
    test_csv = os.path.join(args.data_dir, "test.csv")
    test_df = pd.read_csv(test_csv)
    accelerator.print(f"Test samples: {len(test_df)}")

    encoder = PairEncoder(tokenizer=tokenizer, max_length=args.max_length)
    test_examples = build_test_examples(test_df, encoder, accelerator)
    test_dataset = PreferenceDataset(test_examples)
    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=args.pad_to_multiple_of,
        return_tensors="pt",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.per_device_eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    model = make_model(model_dir, len(LABEL_COLUMNS), tokenizer.pad_token_id, args.attn_implementation)
    model, test_loader = accelerator.prepare(model, test_loader)
    model.eval()

    rows = []
    for batch in tqdm(test_loader, desc="Test", disable=not accelerator.is_local_main_process):
        row_idx = batch.pop("row_idx")
        with torch.no_grad():
            probs = F.softmax(model(**batch).logits.float(), dim=-1)
        gathered_idx = accelerator.gather_for_metrics(row_idx).cpu().numpy()
        gathered_probs = accelerator.gather_for_metrics(probs).cpu().numpy()
        rows.append(pd.DataFrame({"row_idx": gathered_idx, "pa": gathered_probs[:, 0], "pb": gathered_probs[:, 1], "pt": gathered_probs[:, 2]}))

    if accelerator.is_main_process:
        pred_df = pd.concat(rows, ignore_index=True)
        pred_df = pred_df.drop_duplicates("row_idx", keep="first").sort_values("row_idx")
        submission = pd.DataFrame(
            {
                "id": test_df.iloc[pred_df["row_idx"].values]["id"].values,
                "winner_model_a": pred_df["pa"].values,
                "winner_model_b": pred_df["pb"].values,
                "winner_tie": pred_df["pt"].values,
            }
        )
        os.makedirs(args.output_dir, exist_ok=True)
        out_path = os.path.join(args.output_dir, "submission.csv")
        submission.to_csv(out_path, index=False)
        print(f"Submission saved to {out_path}")
        print(submission.head().to_string(index=False))
        print(submission[["winner_model_a", "winner_model_b", "winner_tie"]].describe().to_string())


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.run_name is None:
        args.run_name = os.environ.get("RUN_NAME", "sft_3class_full")

    torch.set_float32_matmul_precision("high")
    set_seed(args.seed)
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, mixed_precision="bf16")
    accelerator.print(f"Run name: {args.run_name}")
    accelerator.print(f"Output dir: {args.output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    best_dir = os.path.join(args.output_dir, "best_model")
    if not args.inference_only:
        best_dir = train(args, accelerator, tokenizer)

    accelerator.wait_for_everyone()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not args.train_only:
        run_inference(args, accelerator, tokenizer, best_dir)


if __name__ == "__main__":
    main()
