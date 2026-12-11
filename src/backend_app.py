"""Stage 5: Educational Healthcare Risk Intelligence Backend API (Flask).

Serves dataset audits, model evaluation metrics, input schema metadata,
and survey-indicator risk pattern analysis using the separately trained
preprocessors and models for all three BRFSS 2015 datasets.

Educational healthcare data-analysis prototype only:
- Does NOT diagnose diabetes or predict future diabetes.
- Never merges the three datasets.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Literal, Optional

import joblib
import pandas as pd
from flask import Flask, Response, jsonify, request
from pydantic import BaseModel, Field, ValidationError


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_ROOT = os.path.join(PROJECT_ROOT, "processed")
MODELS_ROOT = os.path.join(PROJECT_ROOT, "models")

DISCLAIMER = (
    "Educational healthcare data-analysis prototype only. "
    "Outputs reflect statistical patterns from historical BRFSS 2015 survey data "
    "and do NOT diagnose diabetes, predict future diabetes, or replace medical advice."
)

RAW_FEATURE_ORDER: List[str] = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

DATASET_KEYS = ("diabetes_binary", "diabetes_binary_5050split", "diabetes_012")
ALGO_KEYS = ("logistic_regression", "random_forest", "gradient_boosting")

DATASET_CLASS_NAMES: Dict[str, List[str]] = {
    "diabetes_binary": ["No Diabetes", "Diabetes"],
    "diabetes_binary_5050split": ["No Diabetes", "Diabetes"],
    "diabetes_012": ["No Diabetes", "Prediabetes", "Diabetes"],
}

FEATURE_SCHEMA: List[Dict[str, Any]] = [
    {"name": "HighBP", "label": "High Blood Pressure", "type": "binary", "min": 0, "max": 1, "default": 0, "description": "0 = No, 1 = Told blood pressure is high"},
    {"name": "HighChol", "label": "High Cholesterol", "type": "binary", "min": 0, "max": 1, "default": 0, "description": "0 = No, 1 = Told cholesterol is high"},
    {"name": "CholCheck", "label": "Cholesterol Check (5 yrs)", "type": "binary", "min": 0, "max": 1, "default": 1, "description": "0 = No, 1 = Checked within past 5 years"},
    {"name": "BMI", "label": "Body Mass Index (BMI)", "type": "integer", "min": 12, "max": 98, "default": 27, "description": "Whole-number BMI (e.g., 18-45)"},
    {"name": "Smoker", "label": "Smoked 100+ Cigarettes", "type": "binary", "min": 0, "max": 1, "default": 0, "description": "0 = No, 1 = Smoked at least 100 cigarettes in lifetime"},
    {"name": "Stroke", "label": "History of Stroke", "type": "binary", "min": 0, "max": 1, "default": 0, "description": "0 = No, 1 = Ever told had a stroke"},
    {"name": "HeartDiseaseorAttack", "label": "Heart Disease or Attack", "type": "binary", "min": 0, "max": 1, "default": 0, "description": "0 = No, 1 = Coronary heart disease or myocardial infarction"},
    {"name": "PhysActivity", "label": "Physical Activity (30 days)", "type": "binary", "min": 0, "max": 1, "default": 1, "description": "0 = No, 1 = Physical activity outside job in past 30 days"},
    {"name": "Fruits", "label": "Daily Fruit Consumption", "type": "binary", "min": 0, "max": 1, "default": 1, "description": "0 = No, 1 = Consumes fruit 1 or more times per day"},
    {"name": "Veggies", "label": "Daily Vegetable Consumption", "type": "binary", "min": 0, "max": 1, "default": 1, "description": "0 = No, 1 = Consumes vegetables 1 or more times per day"},
    {"name": "HvyAlcoholConsump", "label": "Heavy Alcohol Consumption", "type": "binary", "min": 0, "max": 1, "default": 0, "description": "0 = No, 1 = Adult men >=14 drinks/wk or women >=7 drinks/wk"},
    {"name": "AnyHealthcare", "label": "Has Healthcare Coverage", "type": "binary", "min": 0, "max": 1, "default": 1, "description": "0 = No, 1 = Has any kind of health care coverage"},
    {"name": "NoDocbcCost", "label": "Avoided Doctor Due to Cost", "type": "binary", "min": 0, "max": 1, "default": 0, "description": "0 = No, 1 = Needed doctor in past 12 months but could not afford"},
    {"name": "GenHlth", "label": "General Health Rating", "type": "ordinal", "min": 1, "max": 5, "default": 2, "description": "1 = Excellent, 2 = Very Good, 3 = Good, 4 = Fair, 5 = Poor"},
    {"name": "MentHlth", "label": "Poor Mental Health Days", "type": "integer", "min": 0, "max": 30, "default": 0, "description": "Days of poor mental health in past 30 days (0-30)"},
    {"name": "PhysHlth", "label": "Poor Physical Health Days", "type": "integer", "min": 0, "max": 30, "default": 0, "description": "Days of poor physical health/injury in past 30 days (0-30)"},
    {"name": "DiffWalk", "label": "Difficulty Walking/Stairs", "type": "binary", "min": 0, "max": 1, "default": 0, "description": "0 = No, 1 = Serious difficulty walking or climbing stairs"},
    {"name": "Sex", "label": "Sex", "type": "binary", "min": 0, "max": 1, "default": 0, "description": "0 = Female, 1 = Male"},
    {"name": "Age", "label": "Age Category (1-13)", "type": "ordinal", "min": 1, "max": 13, "default": 7, "description": "1 = 18-24 up to 13 = 80+ (5-year brackets)"},
    {"name": "Education", "label": "Education Level (1-6)", "type": "ordinal", "min": 1, "max": 6, "default": 5, "description": "1 = Never attended up to 6 = College 4+ years"},
    {"name": "Income", "label": "Income Level (1-8)", "type": "ordinal", "min": 1, "max": 8, "default": 6, "description": "1 = <$10,000 up to 8 = $75,000+"},
]


class HealthProfileInput(BaseModel):
    HighBP: int = Field(ge=0, le=1)
    HighChol: int = Field(ge=0, le=1)
    CholCheck: int = Field(ge=0, le=1)
    BMI: int = Field(ge=12, le=98)
    Smoker: int = Field(ge=0, le=1)
    Stroke: int = Field(ge=0, le=1)
    HeartDiseaseorAttack: int = Field(ge=0, le=1)
    PhysActivity: int = Field(ge=0, le=1)
    Fruits: int = Field(ge=0, le=1)
    Veggies: int = Field(ge=0, le=1)
    HvyAlcoholConsump: int = Field(ge=0, le=1)
    AnyHealthcare: int = Field(ge=0, le=1)
    NoDocbcCost: int = Field(ge=0, le=1)
    GenHlth: int = Field(ge=1, le=5)
    MentHlth: int = Field(ge=0, le=30)
    PhysHlth: int = Field(ge=0, le=30)
    DiffWalk: int = Field(ge=0, le=1)
    Sex: int = Field(ge=0, le=1)
    Age: int = Field(ge=1, le=13)
    Education: int = Field(ge=1, le=6)
    Income: int = Field(ge=1, le=8)


class AnalyzeRequest(BaseModel):
    dataset: Literal["diabetes_binary", "diabetes_binary_5050split", "diabetes_012"] = "diabetes_binary_5050split"
    algorithm: Literal["logistic_regression", "random_forest", "gradient_boosting", "all"] = "all"
    features: HealthProfileInput


class ArtifactRegistry:
    """Loads preprocessors, trained models, and evaluation reports once."""

    def __init__(self) -> None:
        self.preprocessors: Dict[str, Any] = {}
        self.models: Dict[str, Dict[str, Any]] = {}
        self.datasets_summary: Dict[str, Any] = {}
        self.metrics_summary: Dict[str, Any] = {}
        self.confusion_matrices: Dict[str, Any] = {}
        self.load_all()

    def load_all(self) -> None:
        with open(os.path.join(PROCESSED_ROOT, "all_datasets_summary.json"), "r", encoding="utf-8") as f:
            self.datasets_summary = json.load(f)
        with open(os.path.join(MODELS_ROOT, "metrics_summary.json"), "r", encoding="utf-8") as f:
            self.metrics_summary = json.load(f)
        with open(os.path.join(MODELS_ROOT, "confusion_matrices.json"), "r", encoding="utf-8") as f:
            self.confusion_matrices = json.load(f)

        for ds in DATASET_KEYS:
            prep_path = os.path.join(PROCESSED_ROOT, ds, "preprocessor.joblib")
            self.preprocessors[ds] = joblib.load(prep_path)
            self.models[ds] = {}
            for algo in ALGO_KEYS:
                model_path = os.path.join(MODELS_ROOT, ds, f"{algo}.joblib")
                self.models[ds][algo] = joblib.load(model_path)


def summarize_profile_indicators(profile: HealthProfileInput) -> List[Dict[str, str]]:
    """Highlight notable survey indicators from the submitted profile (non-diagnostic)."""
    highlights: List[Dict[str, str]] = []
    if profile.HighBP == 1:
        highlights.append({"indicator": "HighBP", "status": "risk_factor", "detail": "High blood pressure reported"})
    if profile.HighChol == 1:
        highlights.append({"indicator": "HighChol", "status": "risk_factor", "detail": "High cholesterol reported"})
    if profile.BMI >= 30:
        highlights.append({"indicator": "BMI", "status": "risk_factor", "detail": f"BMI {profile.BMI} falls in the 30+ category"})
    elif profile.BMI >= 25:
        highlights.append({"indicator": "BMI", "status": "moderate", "detail": f"BMI {profile.BMI} falls in the 25-29 range"})
    if profile.GenHlth >= 4:
        highlights.append({"indicator": "GenHlth", "status": "risk_factor", "detail": f"General health rated {profile.GenHlth}/5 (Fair or Poor)"})
    if profile.DiffWalk == 1:
        highlights.append({"indicator": "DiffWalk", "status": "risk_factor", "detail": "Difficulty walking or climbing stairs reported"})
    if profile.HeartDiseaseorAttack == 1:
        highlights.append({"indicator": "HeartDiseaseorAttack", "status": "risk_factor", "detail": "History of heart disease or heart attack reported"})
    if profile.Stroke == 1:
        highlights.append({"indicator": "Stroke", "status": "risk_factor", "detail": "History of stroke reported"})
    if profile.PhysActivity == 1:
        highlights.append({"indicator": "PhysActivity", "status": "protective", "detail": "Recent physical activity reported"})
    else:
        highlights.append({"indicator": "PhysActivity", "status": "risk_factor", "detail": "No recent physical activity reported"})
    return highlights


def risk_tier_from_score(score: float) -> str:
    if score < 0.30:
        return "Lower Pattern Similarity"
    if score < 0.60:
        return "Moderate Pattern Similarity"
    return "Elevated Pattern Similarity"


def create_app(registry: Optional[ArtifactRegistry] = None) -> Flask:
    app = Flask(__name__)
    reg = registry or ArtifactRegistry()

    @app.after_request
    def add_cors_headers(resp: Response) -> Response:
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return resp

    @app.get("/health")
    def health():
        model_count = sum(len(v) for v in reg.models.values())
        return jsonify({
            "status": "ok",
            "datasets_loaded": list(reg.preprocessors.keys()),
            "models_loaded": model_count,
            "disclaimer": DISCLAIMER,
        })

    @app.get("/api/schema")
    def get_schema():
        return jsonify({
            "datasets": list(DATASET_KEYS),
            "algorithms": list(ALGO_KEYS),
            "features": FEATURE_SCHEMA,
            "disclaimer": DISCLAIMER,
        })

    @app.get("/api/datasets")
    def get_datasets():
        return jsonify({
            "datasets": reg.datasets_summary,
            "disclaimer": DISCLAIMER,
        })

    @app.get("/api/models")
    def get_models():
        return jsonify({
            "metrics": reg.metrics_summary,
            "confusion_matrices": reg.confusion_matrices,
            "disclaimer": DISCLAIMER,
        })

    @app.get("/api/chart/model-comparison")
    def get_comparison_chart():
        svg_path = os.path.join(MODELS_ROOT, "model_comparison_chart.svg")
        with open(svg_path, "r", encoding="utf-8") as f:
            svg_content = f.read()
        return Response(svg_content, mimetype="image/svg+xml")

    @app.post("/api/analyze")
    def analyze_profile():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Invalid or missing JSON request body."}), 400
        try:
            req = AnalyzeRequest.model_validate(payload)
        except ValidationError as exc:
            return jsonify({"error": "Validation failed", "details": exc.errors()}), 400

        ds_key = req.dataset
        preprocessor = reg.preprocessors[ds_key]
        class_names = DATASET_CLASS_NAMES[ds_key]

        raw_dict = req.features.model_dump()
        raw_df = pd.DataFrame([raw_dict], columns=RAW_FEATURE_ORDER)
        transformed_arr = preprocessor.transform(raw_df)
        out_cols = list(preprocessor.get_feature_names_out())
        X_input = pd.DataFrame(transformed_arr, columns=out_cols)

        selected_algos = list(ALGO_KEYS) if req.algorithm == "all" else [req.algorithm]
        results = {}

        for algo in selected_algos:
            model = reg.models[ds_key][algo]
            pred_idx = int(model.predict(X_input)[0])
            probs = model.predict_proba(X_input)[0]

            prob_map = {
                cname: round(float(probs[i]), 4)
                for i, cname in enumerate(class_names)
            }
            # Risk score = probability of diabetes (or prediabetes + diabetes for 3-class)
            elevated_score = (
                float(probs[1] + probs[2]) if ds_key == "diabetes_012" else float(probs[1])
            )

            results[algo] = {
                "algorithm_label": reg.metrics_summary[ds_key]["models"][algo]["algorithm_label"],
                "predicted_class_index": pred_idx,
                "predicted_group": class_names[pred_idx],
                "class_probabilities": prob_map,
                "elevated_risk_pattern_score": round(elevated_score, 4),
                "risk_tier": risk_tier_from_score(elevated_score),
            }

        return jsonify({
            "dataset": ds_key,
            "dataset_label": reg.metrics_summary[ds_key]["display_name"],
            "results": results,
            "profile_indicators": summarize_profile_indicators(req.features),
            "disclaimer": DISCLAIMER,
        })

    return app


if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
