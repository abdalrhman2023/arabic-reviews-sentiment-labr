"""Train and evaluate leak-free TF-IDF baselines on LABR splits."""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict

os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    BASELINE_METRICS_PATH,
    CONFIG,
    RESULTS_DIR,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)
from src.preprocessing import clean_arabic_text


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load persisted UTF-8-SIG splits and re-apply light cleaning consistently."""
    train_df = pd.read_csv(TRAIN_SPLIT_PATH, encoding="utf-8-sig")
    val_df = pd.read_csv(VAL_SPLIT_PATH, encoding="utf-8-sig")
    test_df = pd.read_csv(TEST_SPLIT_PATH, encoding="utf-8-sig")

    for df in (train_df, val_df, test_df):
        df["clean_text"] = df["clean_text"].fillna("").astype(str).apply(clean_arabic_text)
        df["label"] = df["label"].astype(int)

    return train_df, val_df, test_df


def build_baselines() -> Dict[str, Pipeline]:
    """Build Baseline 1 (Word TF-IDF + Balanced LogReg) and Baseline 2 (Word+Char TF-IDF + Balanced LinearSVC)."""
    baseline_1 = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=100_000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=CONFIG.seed,
                ),
            ),
        ]
    )

    baseline_2 = Pipeline(
        steps=[
            (
                "features",
                FeatureUnion(
                    transformer_list=[
                        (
                            "word_tfidf",
                            TfidfVectorizer(
                                analyzer="word",
                                ngram_range=(1, 2),
                                sublinear_tf=True,
                                min_df=2,
                                max_features=100_000,
                            ),
                        ),
                        (
                            "char_tfidf",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                sublinear_tf=True,
                                min_df=5,
                                max_features=100_000,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "clf",
                LinearSVC(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=CONFIG.seed,
                ),
            ),
        ]
    )

    return {
        "baseline_1_word_tfidf_logreg": baseline_1,
        "baseline_2_word_char_tfidf_linearsvc": baseline_2,
    }


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute Macro-F1 (primary), Weighted-F1, Accuracy, per-class metrics, and confusion matrix."""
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

    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=label_ids).tolist(),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df, val_df, test_df = load_splits()

    X_train, y_train = train_df["clean_text"].values, train_df["label"].values
    X_val, y_val = val_df["clean_text"].values, val_df["label"].values
    X_test, y_test = test_df["clean_text"].values, test_df["label"].values

    classes = np.array(list(range(CONFIG.num_classes)))
    train_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    train_class_weights = {
        CONFIG.label_names[int(c)]: float(w) for c, w in zip(classes, train_weights)
    }

    pipelines = build_baselines()
    results: Dict[str, Any] = {
        "dataset": CONFIG.dataset_name,
        "num_classes": CONFIG.num_classes,
        "label_names": {str(k): v for k, v in CONFIG.label_names.items()},
        "seed": CONFIG.seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "train_class_weights_balanced": train_class_weights,
        "models": {},
    }

    model_descriptions = {
        "baseline_1_word_tfidf_logreg": "Word TF-IDF (1-2 n-grams) + Balanced LogisticRegression",
        "baseline_2_word_char_tfidf_linearsvc": "Word (1-2) + Char_wb (3-5) TF-IDF + Balanced LinearSVC",
    }

    print("=" * 72)
    print("Training & Evaluating Leak-Free Baselines (TF-IDF fit on Train only)")
    print(f"Split sizes -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    print(f"Train balanced weights: {train_class_weights}")

    for key, pipe in pipelines.items():
        print(f"\n--- Fitting {model_descriptions[key]} ---")
        pipe.fit(X_train, y_train)

        val_pred = pipe.predict(X_val)
        test_pred = pipe.predict(X_test)

        val_metrics = evaluate_predictions(y_val, val_pred)
        test_metrics = evaluate_predictions(y_test, test_pred)

        results["models"][key] = {
            "description": model_descriptions[key],
            "val": val_metrics,
            "test": test_metrics,
        }

        print(
            f"  [VAL ] Macro-F1: {val_metrics['macro_f1']:.4f} | "
            f"Weighted-F1: {val_metrics['weighted_f1']:.4f} | "
            f"Accuracy: {val_metrics['accuracy']:.4f}"
        )
        print(
            f"  [TEST] Macro-F1: {test_metrics['macro_f1']:.4f} | "
            f"Weighted-F1: {test_metrics['weighted_f1']:.4f} | "
            f"Accuracy: {test_metrics['accuracy']:.4f}"
        )
        for cls_name, cls_stats in test_metrics["per_class"].items():
            print(
                f"    Test {cls_name:8s} -> P: {cls_stats['precision']:.4f}, "
                f"R: {cls_stats['recall']:.4f}, F1: {cls_stats['f1']:.4f} "
                f"(n={cls_stats['support']})"
            )

    with open(BASELINE_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print(f"Saved baseline metrics to {BASELINE_METRICS_PATH}")


if __name__ == "__main__":
    main()
