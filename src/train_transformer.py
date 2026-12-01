"""Fine-tune Arabic Transformer models (MARBERTv2 / AraBERTv02) on LABR splits."""

import argparse
import inspect
import json
import math
import os
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config import (
    CONFIG,
    ProjectConfig,
    RESULTS_DIR,
    SAVED_MODEL_DIR,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)
from src.preprocessing import clean_arabic_text


class WeightedTrainer(Trainer):
    """Hugging Face Trainer supporting optional class-weighted Cross-Entropy loss."""

    def __init__(
        self,
        *args: Any,
        class_weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, torch.Tensor],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> Any:
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        if self.class_weights is not None and labels is not None:
            loss_fct = torch.nn.CrossEntropyLoss(
                weight=self.class_weights.to(device=logits.device, dtype=torch.float32)
            )
            loss = loss_fct(
                logits.float().view(-1, self.model.config.num_labels),
                labels.view(-1),
            )
        else:
            loss = outputs.get("loss")

        return (loss, outputs) if return_outputs else loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Arabic Transformer (MARBERTv2 / AraBERTv02) on LABR."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="UBC-NLP/MARBERTv2",
        help="Hugging Face model ID (e.g. UBC-NLP/MARBERTv2 or aubmindlab/bert-base-arabertv02).",
    )
    parser.add_argument(
        "--use_class_weights",
        action="store_true",
        help="Use balanced Cross-Entropy class weights computed strictly from train_df.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=CONFIG.max_length,
        help="Maximum sequence length for tokenization (default: 128).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Per-device train/eval batch size (default: 16).",
    )
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=2,
        help="Gradient accumulation steps (default: 2).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="Learning rate (default: 2e-5).",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=CONFIG.num_classes,
        help="Number of sentiment classes: 3 or 5 (default: 3).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(SAVED_MODEL_DIR),
        help="Directory to save the best model checkpoint and tokenizer.",
    )
    parser.add_argument(
        "--metrics_path",
        type=str,
        default=str(RESULTS_DIR / "transformer_val_metrics.json"),
        help="JSON path to save validation metrics.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Limit train/val to 200/50 samples and 1 epoch for safe local verification.",
    )
    return parser.parse_args()


def _stratified_subsample(df: pd.DataFrame, n_samples: int, seed: int) -> pd.DataFrame:
    """Take a stratified subsample of size n_samples when smaller than len(df)."""
    if len(df) <= n_samples:
        return df.reset_index(drop=True)
    sub_df, _ = train_test_split(
        df,
        train_size=n_samples,
        stratify=df["label"],
        random_state=seed,
    )
    return sub_df.reset_index(drop=True)


def _build_training_arguments(
    checkpoint_dir: Path,
    args: argparse.Namespace,
    epochs: int,
    num_train_samples: int,
    seed: int,
) -> TrainingArguments:
    """Build TrainingArguments handling both older and newer transformers parameter names."""
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    use_fp16 = torch.cuda.is_available()

    kwargs: Dict[str, Any] = {
        "output_dir": str(checkpoint_dir),
        "learning_rate": args.lr,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_train_epochs": epochs,
        "weight_decay": 0.01,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "save_total_limit": 1,
        "logging_strategy": "epoch",
        "fp16": use_fp16,
        "seed": seed,
        "data_seed": seed,
    }

    steps_per_epoch = max(1, math.ceil(num_train_samples / max(1, args.batch_size * args.grad_accum)))
    kwargs["warmup_steps"] = max(1, int(0.1 * steps_per_epoch * epochs))

    if "eval_strategy" in ta_params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    if "report_to" in ta_params:
        kwargs["report_to"] = "none"

    if "use_cpu" in ta_params and not torch.cuda.is_available():
        kwargs["use_cpu"] = True
    elif "no_cuda" in ta_params and not torch.cuda.is_available():
        kwargs["no_cuda"] = True

    return TrainingArguments(**kwargs)


def _build_trainer(
    model: torch.nn.Module,
    training_args: TrainingArguments,
    train_dataset: Dataset,
    val_dataset: Dataset,
    tokenizer: Any,
    data_collator: DataCollatorWithPadding,
    compute_metrics: Any,
    class_weights: Optional[torch.Tensor],
) -> WeightedTrainer:
    """Instantiate WeightedTrainer handling processing_class vs tokenizer parameter."""
    trainer_params = inspect.signature(Trainer.__init__).parameters
    kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=2)],
        "class_weights": class_weights,
    }
    if "processing_class" in trainer_params:
        kwargs["processing_class"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer
    return WeightedTrainer(**kwargs)


def _compute_detailed_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cfg: ProjectConfig,
) -> Dict[str, Any]:
    """Compute Macro-F1 (primary), Weighted-F1, Accuracy, per-class metrics, and confusion matrix."""
    label_ids = list(range(cfg.num_classes))
    target_names = cfg.target_names

    report = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in target_names
    }
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=label_ids).tolist(),
    }


def main() -> None:
    args = parse_args()
    cfg = ProjectConfig(num_classes=args.num_classes)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    set_seed(cfg.seed)

    output_dir = Path(args.output_dir)
    metrics_path = Path(args.metrics_path)
    checkpoint_dir = output_dir / "_checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_SPLIT_PATH, encoding="utf-8-sig")
    val_df = pd.read_csv(VAL_SPLIT_PATH, encoding="utf-8-sig")

    for df in (train_df, val_df):
        df["clean_text"] = df["clean_text"].fillna("").astype(str).apply(clean_arabic_text)
        df["label"] = df["label"].astype(int)

    epochs = args.epochs
    if args.dry_run:
        train_df = _stratified_subsample(train_df, 200, cfg.seed)
        val_df = _stratified_subsample(val_df, 50, cfg.seed)
        epochs = 1
        print("=" * 72)
        print("[DRY-RUN] Limiting train=200, val=50, epochs=1 for safe local verification.")

    # Compute class weights strictly on train_df only (zero leakage)
    class_weights_tensor: Optional[torch.Tensor] = None
    train_class_weights_dict: Optional[Dict[str, float]] = None
    if args.use_class_weights:
        classes = np.arange(cfg.num_classes)
        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=train_df["label"].values,
        )
        class_weights_tensor = torch.tensor(weights, dtype=torch.float32)
        train_class_weights_dict = {
            cfg.label_names[int(c)]: float(w) for c, w in zip(classes, weights)
        }

    print("=" * 72)
    print(f"Model:             {args.model_name}")
    print(f"Device:            {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Use class weights: {args.use_class_weights}")
    if train_class_weights_dict is not None:
        print(f"Train weights:     {train_class_weights_dict}")
    print(f"Train samples:     {len(train_df):,} | Val samples: {len(val_df):,}")
    print(f"Max length:        {args.max_length} | Batch: {args.batch_size} | GradAccum: {args.grad_accum} | Epochs: {epochs} | LR: {args.lr}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    id2label = {i: cfg.label_names[i] for i in range(cfg.num_classes)}
    label2id = {v: k for k, v in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=cfg.num_classes,
        id2label=id2label,
        label2id=label2id,
    )

    def tokenize_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            batch["clean_text"],
            truncation=True,
            max_length=args.max_length,
        )

    train_hf = Dataset.from_pandas(
        train_df[["clean_text", "label"]], preserve_index=False
    ).map(tokenize_batch, batched=True, remove_columns=["clean_text"])
    val_hf = Dataset.from_pandas(
        val_df[["clean_text", "label"]], preserve_index=False
    ).map(tokenize_batch, batched=True, remove_columns=["clean_text"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(eval_pred: Any) -> Dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
            "accuracy": float(accuracy_score(labels, preds)),
        }

    training_args = _build_training_arguments(
        checkpoint_dir=checkpoint_dir,
        args=args,
        epochs=epochs,
        num_train_samples=len(train_df),
        seed=cfg.seed,
    )
    trainer = _build_trainer(
        model=model,
        training_args=training_args,
        train_dataset=train_hf,
        val_dataset=val_hf,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        class_weights=class_weights_tensor,
    )

    trainer.train()

    # Final validation evaluation using the loaded best checkpoint
    val_pred_output = trainer.predict(val_hf)
    val_preds = np.argmax(val_pred_output.predictions, axis=-1)
    val_metrics = _compute_detailed_metrics(val_df["label"].values, val_preds, cfg)

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    if checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir, ignore_errors=True)

    payload = {
        "model_name": args.model_name,
        "num_classes": cfg.num_classes,
        "use_class_weights": bool(args.use_class_weights),
        "dry_run": bool(args.dry_run),
        "seed": cfg.seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hyperparameters": {
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "epochs": epochs,
            "lr": args.lr,
            "fp16": bool(training_args.fp16),
        },
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
        },
        "train_class_weights_balanced": train_class_weights_dict,
        "val": val_metrics,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("\n--- Validation Results (Best Checkpoint) ---")
    print(
        f"Macro-F1: {val_metrics['macro_f1']:.4f} | "
        f"Weighted-F1: {val_metrics['weighted_f1']:.4f} | "
        f"Accuracy: {val_metrics['accuracy']:.4f}"
    )
    print(f"Saved best model to: {output_dir}")
    print(f"Saved val metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
