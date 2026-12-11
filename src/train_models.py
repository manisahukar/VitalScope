"""Stage 4: Machine Learning Model Development for Healthcare Risk Intelligence.

Trains 3 algorithms separately on each of the 3 preprocessed BRFSS 2015 datasets:
- diabetes_binary (imbalanced binary)
- diabetes_binary_5050split (balanced 50/50 binary)
- diabetes_012 (imbalanced 3-class: No Diabetes, Prediabetes, Diabetes)

Algorithms:
1. Logistic Regression (class_weight="balanced")
2. Random Forest (class_weight="balanced_subsample")
3. Gradient Boosting (HistGradientBoostingClassifier with class_weight="balanced")

Educational healthcare data-analysis prototype only:
- Does NOT merge datasets.
- Does NOT modify original CSV files.
- Uses existing train/test splits and never touches test data during training.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_ROOT = os.path.join(PROJECT_ROOT, "processed")
MODELS_ROOT = os.path.join(PROJECT_ROOT, "models")

DATASETS: Dict[str, Dict[str, object]] = {
    "diabetes_binary": {
        "display_name": "Binary (Imbalanced)",
        "target_col": "Diabetes_binary",
        "class_names": ["No Diabetes", "Diabetes"],
        "is_multiclass": False,
    },
    "diabetes_binary_5050split": {
        "display_name": "Binary (50/50 Split)",
        "target_col": "Diabetes_binary",
        "class_names": ["No Diabetes", "Diabetes"],
        "is_multiclass": False,
    },
    "diabetes_012": {
        "display_name": "3-Class (0/1/2)",
        "target_col": "Diabetes_012",
        "class_names": ["No Diabetes", "Prediabetes", "Diabetes"],
        "is_multiclass": True,
    },
}


def build_models() -> Dict[str, object]:
    """Instantiate fresh estimators with class weighting and fast datathon settings."""
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=6,
            learning_rate=0.08,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=42,
        ),
    }


ALGO_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}


def load_dataset_splits(dataset_key: str, target_col: str):
    """Load preprocessed train/test splits strictly from processed/<dataset_key>/."""
    ds_dir = os.path.join(PROCESSED_ROOT, dataset_key)
    X_train = pd.read_csv(os.path.join(ds_dir, "X_train_preprocessed.csv"))
    X_test = pd.read_csv(os.path.join(ds_dir, "X_test_preprocessed.csv"))
    y_train = pd.read_csv(os.path.join(ds_dir, "y_train.csv"))[target_col].to_numpy()
    y_test = pd.read_csv(os.path.join(ds_dir, "y_test.csv"))[target_col].to_numpy()
    return X_train, X_test, y_train, y_test


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    is_multiclass: bool,
) -> Dict[str, object]:
    """Compute required evaluation metrics and confusion matrix."""
    avg_mode = "macro" if is_multiclass else "binary"
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average=avg_mode, zero_division=0))
    rec = float(recall_score(y_true, y_pred, average=avg_mode, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average=avg_mode, zero_division=0))

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    result: Dict[str, object] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "averaging_mode": avg_mode,
        "confusion_matrix": {
            "labels": class_names,
            "matrix": cm.tolist(),
        },
    }

    if is_multiclass:
        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        per_class = {}
        for cname in class_names:
            cstats = report[cname]
            per_class[cname] = {
                "precision": round(float(cstats["precision"]), 4),
                "recall": round(float(cstats["recall"]), 4),
                "f1_score": round(float(cstats["f1-score"]), 4),
                "support": int(cstats["support"]),
            }
        result["per_class_metrics"] = per_class
        result["weighted_f1"] = round(float(report["weighted avg"]["f1-score"]), 4)

    return result


def generate_comparison_svg(rows: List[Dict[str, object]], out_path: str) -> None:
    """Create a clean, self-contained SVG comparison chart across all 9 models."""
    width = 1020
    height = 500
    pad_l, pad_r, pad_t, pad_b = 300, 50, 72, 52
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    # Group by dataset (3 datasets x 3 models = 9 rows)
    row_h = plot_h / len(rows)
    bar_h = min(13, row_h * 0.34)

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>',
        '  text { font-family: system-ui, -apple-system, Segoe UI, sans-serif; fill: #1e293b; }',
        '  .title { font-size: 16px; font-weight: 700; }',
        '  .subtitle { font-size: 12px; fill: #475569; }',
        '  .label { font-size: 12px; font-weight: 500; }',
        '  .val { font-size: 11px; fill: #334155; }',
        '  .axis { font-size: 11px; fill: #64748b; }',
        '</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        '<text x="24" y="30" class="title">Model Comparison Across All Three BRFSS 2015 Datasets</text>',
        '<text x="24" y="48" class="subtitle">Balanced Accuracy vs. F1-Score (macro for 3-class, binary for 2-class) on held-out leakage-safe test sets</text>',
        # Legend
        '<rect x="730" y="20" width="12" height="12" rx="2" fill="#2563eb"/>',
        '<text x="748" y="30" class="label">Balanced Accuracy</text>',
        '<rect x="875" y="20" width="12" height="12" rx="2" fill="#0d9488"/>',
        '<text x="893" y="30" class="label">F1-Score</text>',
    ]

    for pct in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        x = pad_l + pct * plot_w
        svg_lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        svg_lines.append(f'<text x="{x:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" class="axis">{int(pct * 100)}%</text>')

    for idx, r in enumerate(rows):
        y_center = pad_t + idx * row_h + row_h / 2
        if idx in (3, 6):
            sep_y = pad_t + idx * row_h
            svg_lines.append(f'<line x1="20" y1="{sep_y:.1f}" x2="{width - 20}" y2="{sep_y:.1f}" stroke="#cbd5e1" stroke-width="1"/>')

        label = f"{r['dataset_label']} — {r['algorithm_label']}"
        svg_lines.append(f'<text x="{pad_l - 10}" y="{y_center + 4:.1f}" text-anchor="end" class="label">{label}</text>')

        bal_w = float(r["balanced_accuracy"]) * plot_w
        f1_w = float(r["f1_score"]) * plot_w

        y1 = y_center - bar_h - 1.5
        y2 = y_center + 1.5

        svg_lines.append(f'<rect x="{pad_l}" y="{y1:.1f}" width="{bal_w:.1f}" height="{bar_h:.1f}" rx="2" fill="#2563eb"/>')
        svg_lines.append(f'<text x="{pad_l + bal_w + 5:.1f}" y="{y1 + bar_h - 2:.1f}" class="val">{float(r["balanced_accuracy"]) * 100:.1f}%</text>')

        svg_lines.append(f'<rect x="{pad_l}" y="{y2:.1f}" width="{f1_w:.1f}" height="{bar_h:.1f}" rx="2" fill="#0d9488"/>')
        svg_lines.append(f'<text x="{pad_l + f1_w + 5:.1f}" y="{y2 + bar_h - 2:.1f}" class="val">{float(r["f1_score"]) * 100:.1f}%</text>')

    svg_lines.append('</svg>')
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg_lines))


def verify_saved_model(model_path: str, sample_X: pd.DataFrame) -> bool:
    """Reload model with joblib and verify predict + predict_proba succeed."""
    loaded = joblib.load(model_path)
    preds = loaded.predict(sample_X)
    probs = loaded.predict_proba(sample_X)
    return len(preds) == len(sample_X) and probs.shape[0] == len(sample_X)


def main() -> None:
    os.makedirs(MODELS_ROOT, exist_ok=True)
    all_metrics_rows: List[Dict[str, object]] = []
    multiclass_per_class_rows: List[Dict[str, object]] = []
    metrics_by_dataset: Dict[str, object] = {}
    confusion_matrices: Dict[str, object] = {}

    for ds_key, ds_cfg in DATASETS.items():
        print(f"\n=== Training models for {ds_key} ===")
        X_train, X_test, y_train, y_test = load_dataset_splits(ds_key, str(ds_cfg["target_col"]))
        ds_models_dir = os.path.join(MODELS_ROOT, ds_key)
        os.makedirs(ds_models_dir, exist_ok=True)

        ds_results = {}
        ds_cms = {}
        estimators = build_models()

        for algo_key, estimator in estimators.items():
            t0 = time.time()
            estimator.fit(X_train, y_train)
            train_secs = round(time.time() - t0, 2)

            y_pred = estimator.predict(X_test)
            eval_res = evaluate_predictions(
                y_true=y_test,
                y_pred=y_pred,
                class_names=list(ds_cfg["class_names"]),  # type: ignore[arg-type]
                is_multiclass=bool(ds_cfg["is_multiclass"]),
            )

            model_path = os.path.join(ds_models_dir, f"{algo_key}.joblib")
            joblib.dump(estimator, model_path)
            load_ok = verify_saved_model(model_path, X_test.iloc[:5])
            if not load_ok:
                raise RuntimeError(f"Failed verification reload for {model_path}")

            print(
                f"  [{ALGO_LABELS[algo_key]:19s}] "
                f"Acc={eval_res['accuracy']:.4f} | BalAcc={eval_res['balanced_accuracy']:.4f} | "
                f"Prec={eval_res['precision']:.4f} | Rec={eval_res['recall']:.4f} | "
                f"F1={eval_res['f1_score']:.4f} | Time={train_secs}s | LoadOK={load_ok}"
            )

            ds_results[algo_key] = {
                "algorithm_label": ALGO_LABELS[algo_key],
                "model_file": os.path.relpath(model_path, PROJECT_ROOT).replace("\\", "/"),
                "train_seconds": train_secs,
                "verified_reload": load_ok,
                **{k: v for k, v in eval_res.items() if k != "confusion_matrix"},
            }
            ds_cms[algo_key] = eval_res["confusion_matrix"]

            # Save confusion matrix CSV separately too
            cm_data = eval_res["confusion_matrix"]
            cm_df = pd.DataFrame(
                cm_data["matrix"],
                index=[f"Actual_{c}" for c in cm_data["labels"]],
                columns=[f"Pred_{c}" for c in cm_data["labels"]],
            )
            cm_df.to_csv(os.path.join(ds_models_dir, f"{algo_key}_confusion_matrix.csv"))

            all_metrics_rows.append(
                {
                    "dataset": ds_key,
                    "dataset_label": ds_cfg["display_name"],
                    "algorithm": algo_key,
                    "algorithm_label": ALGO_LABELS[algo_key],
                    "accuracy": eval_res["accuracy"],
                    "balanced_accuracy": eval_res["balanced_accuracy"],
                    "precision": eval_res["precision"],
                    "recall": eval_res["recall"],
                    "f1_score": eval_res["f1_score"],
                    "averaging_mode": eval_res["averaging_mode"],
                    "train_seconds": train_secs,
                    "verified_reload": load_ok,
                }
            )

            if ds_cfg["is_multiclass"]:
                for cname, cvals in eval_res["per_class_metrics"].items():  # type: ignore[union-attr]
                    multiclass_per_class_rows.append(
                        {
                            "dataset": ds_key,
                            "algorithm": algo_key,
                            "algorithm_label": ALGO_LABELS[algo_key],
                            "class_name": cname,
                            **cvals,
                        }
                    )

        metrics_by_dataset[ds_key] = {
            "display_name": ds_cfg["display_name"],
            "target_col": ds_cfg["target_col"],
            "class_names": ds_cfg["class_names"],
            "test_rows": int(len(X_test)),
            "models": ds_results,
        }
        confusion_matrices[ds_key] = ds_cms

    # Save aggregate JSON & CSV outputs
    with open(os.path.join(MODELS_ROOT, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_by_dataset, f, indent=2)

    with open(os.path.join(MODELS_ROOT, "confusion_matrices.json"), "w", encoding="utf-8") as f:
        json.dump(confusion_matrices, f, indent=2)

    pd.DataFrame(all_metrics_rows).to_csv(
        os.path.join(MODELS_ROOT, "metrics_comparison.csv"), index=False
    )
    pd.DataFrame(multiclass_per_class_rows).to_csv(
        os.path.join(MODELS_ROOT, "diabetes_012_per_class_metrics.csv"), index=False
    )

    chart_path = os.path.join(MODELS_ROOT, "model_comparison_chart.svg")
    generate_comparison_svg(all_metrics_rows, chart_path)
    print(f"\nAll 9 models trained, verified, and saved under {MODELS_ROOT}")
    print(f"Saved comparison chart: {chart_path}")


if __name__ == "__main__":
    main()
