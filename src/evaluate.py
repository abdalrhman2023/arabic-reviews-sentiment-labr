"""Evaluate the fine-tuned Transformer in saved_model/ on the unseen test split."""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    CONFIG,
    DATA_DIR,
    RESULTS_DIR,
    SAVED_MODEL_DIR,
    TEST_SPLIT_PATH,
)
from src.preprocessing import clean_arabic_text

TEST_METRICS_PATH = RESULTS_DIR / "test_metrics.json"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
ERROR_ANALYSIS_PATH = DATA_DIR / "error_analysis.csv"


def predict_batches(
    texts: List[str],
    tokenizer: Any,
    model: torch.nn.Module,
    device: torch.device,
    max_length: int,
    batch_size: int = 32,
) -> np.ndarray:
    """Run batched inference and return predicted class probability matrix (N, C)."""
    model.eval()
    all_probs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            all_probs.append(probs)
    return np.vstack(all_probs)


def plot_confusion_matrix(cm: np.ndarray, macro_f1: float, accuracy: float) -> None:
    """Save 200-DPI confusion matrix heatmap with clean English labels."""
    target_names = CONFIG.target_names
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(7.2, 5.8), dpi=200)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        cbar=True,
        linewidths=0.8,
        linecolor="#e0e0e0",
        ax=ax,
    )
    ax.set_title(
        f"Test Confusion Matrix — saved_model/\nMacro-F1 = {macro_f1:.4f} | Accuracy = {accuracy:.4f}",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
    ax.set_ylabel("True Label", fontsize=11, labelpad=8)
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


def export_error_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    top_k: int = 30,
) -> pd.DataFrame:
    """Export top-k highest-confidence misclassified test reviews to CSV (utf-8-sig)."""
    confidences = probs[np.arange(len(y_pred)), y_pred]
    mismatch_mask = y_true != y_pred

    text_source = test_df["raw_text"] if "raw_text" in test_df.columns else test_df["clean_text"]
    errors_df = pd.DataFrame(
        {
            "text": text_source.values[mismatch_mask],
            "true_label": [CONFIG.label_names[int(idx)] for idx in y_true[mismatch_mask]],
            "pred_label": [CONFIG.label_names[int(idx)] for idx in y_pred[mismatch_mask]],
            "confidence": confidences[mismatch_mask],
        }
    )
    errors_df = (
        errors_df.sort_values(by="confidence", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    errors_df.to_csv(ERROR_ANALYSIS_PATH, index=False, encoding="utf-8-sig")
    return errors_df


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not SAVED_MODEL_DIR.exists() or not (SAVED_MODEL_DIR / "config.json").exists():
        raise FileNotFoundError(
            f"No trained model found in {SAVED_MODEL_DIR}. Place your Colab model there first."
        )

    test_df = pd.read_csv(TEST_SPLIT_PATH, encoding="utf-8-sig")
    source_col = "raw_text" if "raw_text" in test_df.columns else "clean_text"
    test_df["clean_text"] = (
        test_df[source_col].fillna("").astype(str).apply(clean_arabic_text)
    )
    test_df["label"] = test_df["label"].astype(int)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(SAVED_MODEL_DIR), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(SAVED_MODEL_DIR), local_files_only=True
    ).to(device)

    probs = predict_batches(
        texts=test_df["clean_text"].tolist(),
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_length=CONFIG.max_length,
        batch_size=32,
    )
    y_true = test_df["label"].values
    y_pred = np.argmax(probs, axis=-1)

    label_ids = list(range(CONFIG.num_classes))
    target_names = CONFIG.target_names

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

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    metrics_payload: Dict[str, Any] = {
        "dataset": CONFIG.dataset_name,
        "split": "test",
        "num_samples": int(len(test_df)),
        "num_classes": CONFIG.num_classes,
        "model_dir": str(SAVED_MODEL_DIR),
        "base_model": getattr(model.config, "_name_or_path", str(SAVED_MODEL_DIR)),
        "max_length": CONFIG.max_length,
        "device_used": str(device),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "accuracy": accuracy,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }

    with open(TEST_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    plot_confusion_matrix(cm=cm, macro_f1=macro_f1, accuracy=accuracy)
    errors_df = export_error_analysis(
        test_df=test_df, y_true=y_true, y_pred=y_pred, probs=probs, top_k=30
    )

    print("=" * 72)
    print(f"Test Evaluation on {TEST_SPLIT_PATH} (N={len(test_df):,}, device={device})")
    print(f"Model directory: {SAVED_MODEL_DIR}")
    print(f"Macro-F1:    {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")
    print(f"Accuracy:    {accuracy:.4f}")
    print("\nPer-class metrics:")
    for name, stats in per_class.items():
        print(
            f"  {name:10s} -> P: {stats['precision']:.4f}, "
            f"R: {stats['recall']:.4f}, F1: {stats['f1']:.4f} (n={stats['support']})"
        )
    print(f"\nSaved metrics:          {TEST_METRICS_PATH}")
    print(f"Saved confusion matrix: {CONFUSION_MATRIX_PATH}")
    print(f"Saved top {len(errors_df)} errors:     {ERROR_ANALYSIS_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
