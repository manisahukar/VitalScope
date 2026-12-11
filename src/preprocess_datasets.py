"""Separate data-quality auditing and leakage-safe preprocessing pipelines
for all three BRFSS 2015 diabetes health indicator datasets.

Educational healthcare data-analysis prototype only:
- Does NOT merge the three datasets.
- Does NOT modify or delete the original CSV files.
- Fits all scaling transformers strictly on training splits to prevent leakage.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.utils.class_weight import compute_class_weight


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_ROOT = os.path.join(PROJECT_ROOT, "processed")

BINARY_FEATURES: List[str] = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
]

CONTINUOUS_SKEWED_FEATURES: List[str] = ["BMI", "MentHlth", "PhysHlth"]
ORDINAL_FEATURES: List[str] = ["GenHlth", "Age", "Education", "Income"]

SCHEMA_RULES: Dict[str, Tuple[str, object]] = {
    "Diabetes_binary": ("set", {0, 1}),
    "Diabetes_012": ("set", {0, 1, 2}),
    **{col: ("set", {0, 1}) for col in BINARY_FEATURES},
    "BMI": ("range", (10, 100)),
    "GenHlth": ("int_range", (1, 5)),
    "MentHlth": ("int_range", (0, 30)),
    "PhysHlth": ("int_range", (0, 30)),
    "Age": ("int_range", (1, 13)),
    "Education": ("int_range", (1, 6)),
    "Income": ("int_range", (1, 8)),
}


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    filename: str
    target_col: str
    class_labels: Dict[int, str]
    description: str


DATASET_SPECS: List[DatasetSpec] = [
    DatasetSpec(
        key="diabetes_binary",
        filename="diabetes_binary_health_indicators_BRFSS2015.csv",
        target_col="Diabetes_binary",
        class_labels={0: "No Diabetes (incl. prediabetes)", 1: "Diabetes"},
        description="Full imbalanced binary dataset (86.07% non-diabetes vs 13.93% diabetes).",
    ),
    DatasetSpec(
        key="diabetes_binary_5050split",
        filename="diabetes_binary_5050split_health_indicators_BRFSS2015.csv",
        target_col="Diabetes_binary",
        class_labels={0: "No Diabetes (incl. prediabetes)", 1: "Diabetes"},
        description="Balanced 50/50 binary subsample (50.00% non-diabetes vs 50.00% diabetes).",
    ),
    DatasetSpec(
        key="diabetes_012",
        filename="diabetes_012_health_indicators_BRFSS2015.csv",
        target_col="Diabetes_012",
        class_labels={0: "No Diabetes", 1: "Prediabetes", 2: "Diabetes"},
        description="Full 3-class dataset separating Prediabetes (1.83%) from No Diabetes (84.24%) and Diabetes (13.93%).",
    ),
]


def resolve_csv_path(filename: str) -> str:
    """Locate CSV in data/ or project root without modifying original files."""
    candidates = [
        os.path.join(PROJECT_ROOT, "data", filename),
        os.path.join(PROJECT_ROOT, filename),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"Could not find {filename} in data/ or project root.")


def run_quality_checks(df: pd.DataFrame, spec: DatasetSpec) -> Dict[str, object]:
    """Audit missing values, dtypes, valid ranges, BMI extremes, and duplicates."""
    features = [c for c in df.columns if c != spec.target_col]

    missing_per_col = {col: int(df[col].isnull().sum()) for col in df.columns}
    raw_dtypes = {col: str(df[col].dtype) for col in df.columns}

    non_integer_cols: List[str] = []
    range_violations: Dict[str, object] = {}

    for col in df.columns:
        series = df[col]
        is_whole = bool((series % 1 == 0).all())
        if not is_whole:
            non_integer_cols.append(col)

        rule_kind, rule_val = SCHEMA_RULES[col]
        if rule_kind == "set":
            invalid = sorted(set(series.unique()) - set(rule_val))  # type: ignore[arg-type]
            if invalid:
                range_violations[col] = {"unexpected_values": [float(v) for v in invalid]}
        elif rule_kind == "int_range":
            lo, hi = rule_val  # type: ignore[misc]
            if series.min() < lo or series.max() > hi or not is_whole:
                range_violations[col] = {
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "expected": [lo, hi],
                }
        elif rule_kind == "range":
            lo, hi = rule_val  # type: ignore[misc]
            if series.min() < lo or series.max() > hi:
                range_violations[col] = {
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "expected": [lo, hi],
                }

    exact_row_dups = int(df.duplicated().sum())
    feature_only_dups = int(df.duplicated(subset=features).sum())
    conflicting_profiles = int((df.groupby(features)[spec.target_col].nunique() > 1).sum())

    vc = df[spec.target_col].value_counts().sort_index()
    vcp = df[spec.target_col].value_counts(normalize=True).sort_index() * 100

    return {
        "dataset_key": spec.key,
        "filename": spec.filename,
        "description": spec.description,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "raw_dtypes": raw_dtypes,
        "missing_values_total": int(sum(missing_per_col.values())),
        "missing_values_per_col": missing_per_col,
        "non_integer_columns": non_integer_cols,
        "valid_value_violations": range_violations,
        "bmi_outliers_summary": {
            "min": float(df["BMI"].min()),
            "max": float(df["BMI"].max()),
            "count_lt_15": int((df["BMI"] < 15).sum()),
            "count_gt_60": int((df["BMI"] > 60).sum()),
        },
        "duplicates": {
            "exact_full_row_duplicates": exact_row_dups,
            "exact_full_row_duplicate_pct": round(exact_row_dups / len(df) * 100, 2),
            "unique_full_rows": int(len(df) - exact_row_dups),
            "feature_profile_duplicates": feature_only_dups,
            "conflicting_label_profiles": conflicting_profiles,
        },
        "original_class_distribution": {
            str(int(k)): {
                "label": spec.class_labels[int(k)],
                "count": int(vc[k]),
                "pct": round(float(vcp[k]), 3),
            }
            for k in vc.index
        },
    }


def downcast_clean_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert verified whole-number float64 columns to compact integer types."""
    out = df.copy()
    for col in out.columns:
        col_min, col_max = out[col].min(), out[col].max()
        if col_min >= 0 and col_max <= 127:
            out[col] = out[col].astype(np.int8)
        else:
            out[col] = out[col].astype(np.int16)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Create a dataset-specific ColumnTransformer:
    - RobustScaler on skewed continuous/count indicators (BMI, MentHlth, PhysHlth)
    - StandardScaler on bounded ordinal indicators (GenHlth, Age, Education, Income)
    - Passthrough on binary (0/1) flags to keep them directly interpretable
    """
    return ColumnTransformer(
        transformers=[
            ("robust_num", RobustScaler(), CONTINUOUS_SKEWED_FEATURES),
            ("standard_ord", StandardScaler(), ORDINAL_FEATURES),
            ("binary_pass", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def leakage_safe_split(
    df: pd.DataFrame, target_col: str, features: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, int]:
    """Split 80/20 using StratifiedGroupKFold grouped by exact feature profile X.

    Grouping by exact feature vector guarantees zero identical feature profiles
    are shared across train and test sets while preserving original class balance.
    """
    groups = pd.util.hash_pandas_object(df[features], index=False)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(df[features], df[target_col], groups))

    X_train = df.iloc[train_idx][features].reset_index(drop=True)
    X_test = df.iloc[test_idx][features].reset_index(drop=True)
    y_train = df.iloc[train_idx][target_col].reset_index(drop=True)
    y_test = df.iloc[test_idx][target_col].reset_index(drop=True)

    # Exact tuple verification to guarantee zero hash-collision or profile overlap
    train_profiles = set(map(tuple, X_train.to_numpy()))
    test_profiles = set(map(tuple, X_test.to_numpy()))
    overlap_count = len(train_profiles & test_profiles)
    if overlap_count != 0:
        raise RuntimeError(f"Leakage check failed: {overlap_count} overlapping profiles.")

    return X_train, X_test, y_train, y_test, overlap_count


def process_single_dataset(spec: DatasetSpec) -> Dict[str, object]:
    """Run quality check, leakage-safe split, separate preprocessing, and export."""
    csv_path = resolve_csv_path(spec.filename)
    raw_df = pd.read_csv(csv_path)

    quality_report = run_quality_checks(raw_df, spec)
    clean_df = downcast_clean_types(raw_df)

    features = [c for c in clean_df.columns if c != spec.target_col]
    X_train, X_test, y_train, y_test, overlap_count = leakage_safe_split(
        clean_df, spec.target_col, features
    )

    # Fit preprocessing strictly on X_train
    preprocessor = build_preprocessor()
    X_train_scaled_arr = preprocessor.fit_transform(X_train)
    X_test_scaled_arr = preprocessor.transform(X_test)
    out_cols = list(preprocessor.get_feature_names_out())

    X_train_scaled = pd.DataFrame(X_train_scaled_arr, columns=out_cols).round(6)
    X_test_scaled = pd.DataFrame(X_test_scaled_arr, columns=out_cols).round(6)

    # Compute balanced class weights strictly from y_train
    classes = np.sort(y_train.unique())
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight_map = {str(int(c)): round(float(w), 4) for c, w in zip(classes, weights)}

    # Save outputs to dataset-specific folder
    out_dir = os.path.join(PROCESSED_ROOT, spec.key)
    os.makedirs(out_dir, exist_ok=True)

    X_train.to_csv(os.path.join(out_dir, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(out_dir, "X_test.csv"), index=False)
    X_train_scaled.to_csv(os.path.join(out_dir, "X_train_preprocessed.csv"), index=False)
    X_test_scaled.to_csv(os.path.join(out_dir, "X_test_preprocessed.csv"), index=False)
    y_train.to_frame(name=spec.target_col).to_csv(os.path.join(out_dir, "y_train.csv"), index=False)
    y_test.to_frame(name=spec.target_col).to_csv(os.path.join(out_dir, "y_test.csv"), index=False)
    joblib.dump(preprocessor, os.path.join(out_dir, "preprocessor.joblib"))

    def dist_summary(y: pd.Series) -> Dict[str, object]:
        vc = y.value_counts().sort_index()
        vcp = y.value_counts(normalize=True).sort_index() * 100
        return {
            str(int(k)): {
                "label": spec.class_labels[int(k)],
                "count": int(vc[k]),
                "pct": round(float(vcp[k]), 3),
            }
            for k in vc.index
        }

    full_report = {
        **quality_report,
        "cleaned_dtypes": {col: str(clean_df[col].dtype) for col in clean_df.columns},
        "split_summary": {
            "strategy": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) grouped by exact feature profile",
            "train_rows": int(len(X_train)),
            "train_pct": round(len(X_train) / len(clean_df) * 100, 2),
            "test_rows": int(len(X_test)),
            "test_pct": round(len(X_test) / len(clean_df) * 100, 2),
            "train_test_feature_profile_overlap": overlap_count,
            "train_class_distribution": dist_summary(y_train),
            "test_class_distribution": dist_summary(y_test),
        },
        "preprocessing_summary": {
            "fitted_on": "X_train_only",
            "robust_scaled_features": CONTINUOUS_SKEWED_FEATURES,
            "standard_scaled_features": ORDINAL_FEATURES,
            "passthrough_binary_features": BINARY_FEATURES,
            "output_feature_order": out_cols,
            "train_balanced_class_weights": class_weight_map,
        },
        "saved_files": [
            "X_train.csv",
            "X_test.csv",
            "X_train_preprocessed.csv",
            "X_test_preprocessed.csv",
            "y_train.csv",
            "y_test.csv",
            "preprocessor.joblib",
            "quality_and_split_report.json",
        ],
    }

    with open(os.path.join(out_dir, "quality_and_split_report.json"), "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    return full_report


def main() -> None:
    os.makedirs(PROCESSED_ROOT, exist_ok=True)
    all_reports = {}
    for spec in DATASET_SPECS:
        print(f"Processing {spec.key} ({spec.filename})...")
        report = process_single_dataset(spec)
        all_reports[spec.key] = report
        sp = report["split_summary"]
        print(
            f"  Done -> Train: {sp['train_rows']:,} | Test: {sp['test_rows']:,} | "
            f"Overlap: {sp['train_test_feature_profile_overlap']}"
        )

    summary_path = os.path.join(PROCESSED_ROOT, "all_datasets_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2)
    print(f"\nSaved combined summary to {summary_path}")


if __name__ == "__main__":
    main()
