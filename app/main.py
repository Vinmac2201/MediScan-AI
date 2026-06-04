from __future__ import annotations

import math
import io
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier

from .xray_features import extract_xray_feature_frame, load_grayscale_image, XRAY_IMAGE_SIZE


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="MediScan AI Backend", version="1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SymptomRequest(BaseModel):
    symptoms: list[str] | None = None
    symptom_ids: list[int] | None = None
    top_k: int = 7


class BloodRequest(BaseModel):
    parameters: dict[str, float] | None = None

    class Config:
        extra = "allow"


class IntegratedDiagnosisRequest(BaseModel):
    """Combined request for symptom + blood + X-ray analysis"""
    symptoms: list[str] | None = None
    symptom_ids: list[int] | None = None
    blood_parameters: dict[str, float] | None = None
    patient_age: int | None = None
    patient_gender: str | None = None
    clinical_notes: str | None = None


FEATURES = [
    "Glucose",
    "Cholesterol",
    "Hemoglobin",
    "Platelets",
    "White Blood Cells",
    "Red Blood Cells",
    "Hematocrit",
    "Mean Corpuscular Volume",
    "Mean Corpuscular Hemoglobin",
    "Mean Corpuscular Hemoglobin Concentration",
    "Insulin",
    "BMI",
    "Systolic Blood Pressure",
    "Diastolic Blood Pressure",
    "Triglycerides",
    "HbA1c",
    "LDL Cholesterol",
    "HDL Cholesterol",
    "ALT",
    "AST",
    "Heart Rate",
    "Creatinine",
    "Troponin",
    "C-reactive Protein",
]

FRONTEND_TO_FEATURE = {
    "glucose": "Glucose",
    "cholesterol": "Cholesterol",
    "hemoglobin": "Hemoglobin",
    "platelets": "Platelets",
    "wbc": "White Blood Cells",
    "rbc": "Red Blood Cells",
    "hematocrit": "Hematocrit",
    "mcv": "Mean Corpuscular Volume",
    "mch": "Mean Corpuscular Hemoglobin",
    "mchc": "Mean Corpuscular Hemoglobin Concentration",
    "insulin": "Insulin",
    "bmi": "BMI",
    "systolicBP": "Systolic Blood Pressure",
    "systolic_bp": "Systolic Blood Pressure",
    "diastolicBP": "Diastolic Blood Pressure",
    "diastolic_bp": "Diastolic Blood Pressure",
    "triglycerides": "Triglycerides",
    "hba1c": "HbA1c",
    "ldl": "LDL Cholesterol",
    "hdl": "HDL Cholesterol",
    "alt": "ALT",
    "ast": "AST",
    "heartRate": "Heart Rate",
    "heart_rate": "Heart Rate",
    "creatinine": "Creatinine",
    "troponin": "Troponin",
    "crp": "C-reactive Protein",
    "cReactiveProtein": "C-reactive Protein",
}

REFERENCE_RANGES = {
    "Glucose": (50.0, 400.0, 90.0),
    "Cholesterol": (100.0, 320.0, 180.0),
    "Hemoglobin": (8.0, 18.0, 14.0),
    "Platelets": (50_000.0, 600_000.0, 250_000.0),
    "White Blood Cells": (2_000.0, 15_000.0, 7_000.0),
    "Red Blood Cells": (3.0, 7.0, 5.0),
    "Hematocrit": (25.0, 60.0, 42.0),
    "Mean Corpuscular Volume": (60.0, 120.0, 90.0),
    "Mean Corpuscular Hemoglobin": (20.0, 40.0, 30.0),
    "Mean Corpuscular Hemoglobin Concentration": (25.0, 38.0, 33.0),
    "Insulin": (1.0, 50.0, 10.0),
    "BMI": (12.0, 45.0, 24.0),
    "Systolic Blood Pressure": (80.0, 220.0, 115.0),
    "Diastolic Blood Pressure": (50.0, 130.0, 75.0),
    "Triglycerides": (40.0, 500.0, 120.0),
    "HbA1c": (4.0, 14.0, 5.3),
    "LDL Cholesterol": (40.0, 260.0, 100.0),
    "HDL Cholesterol": (20.0, 100.0, 50.0),
    "ALT": (5.0, 250.0, 25.0),
    "AST": (5.0, 250.0, 25.0),
    "Heart Rate": (40.0, 180.0, 70.0),
    "Creatinine": (0.4, 10.0, 1.0),
    "Troponin": (0.0, 2.0, 0.01),
    "C-reactive Protein": (0.0, 100.0, 2.0),
}

PDF_PATTERNS = {
    "hemoglobin": [r"Hb(?:emoglobin)?[\s:.-]+(\d+\.?\d*)\s*g/dL", r"Haemoglobin[\s:.-]+(\d+\.?\d*)"],
    "wbc": [r"W\.?B\.?C\.?[\s:.-]+(\d+\.?\d*)\s*(?:cells/mcL|x10\^?3|thou)", r"(?:Leucocyte|Leukocyte|WBC)\s*(?:Count)?[\s:.-]+(\d+\.?\d*)"],
    "rbc": [r"R\.?B\.?C\.?[\s:.-]+(\d+\.?\d*)\s*(?:million|M\s*cells)", r"(?:Red\s*Blood\s*Cell|Erythrocyte)\s*Count[\s:.-]+(\d+\.?\d*)"],
    "platelets": [r"Platelets?[\s:.-]+(\d[\d,]+)", r"Platelet\s*Count[\s:.-]+(\d[\d,]+)"],
    "glucose": [r"(?:Fasting\s)?Glucose[\s:.-]+(\d+\.?\d*)", r"Blood\s*Sugar[\s:.-]+(\d+\.?\d*)", r"(?:FBS|RBS|PPBS)[\s:.-]+(\d+\.?\d*)"],
    "cholesterol": [r"(?:Total\s)?Cholesterol[\s:.-]+(\d+\.?\d*)"],
    "triglycerides": [r"Triglycerides?[\s:.-]+(\d+\.?\d*)"],
    "hdl": [r"HDL[\s-]*(?:Cholesterol)?[\s:.-]+(\d+\.?\d*)"],
    "ldl": [r"LDL[\s-]*(?:Cholesterol)?[\s:.-]+(\d+\.?\d*)"],
    "systolicBP": [r"Blood\s*Pressure[\s:.-]+(\d+)\s*/\s*\d+", r"Systolic[\s:.-]+(\d+)"],
    "diastolicBP": [r"Blood\s*Pressure[\s:.-]+\d+\s*/\s*(\d+)", r"Diastolic[\s:.-]+(\d+)"],
    "heartRate": [r"Heart\s*Rate[\s:.-]+(\d+)", r"Pulse[\s:.-]+(\d+)"],
    "hba1c": [r"HbA1c[\s:.-]+(\d+\.?\d*)", r"Glycated\s*Haemoglobin[\s:.-]+(\d+\.?\d*)"],
    "creatinine": [r"(?:Serum\s)?Creatinine[\s:.-]+(\d+\.?\d*)"],
    "alt": [r"(?:ALT|SGPT)[\s:.-]+(\d+\.?\d*)"],
    "ast": [r"(?:AST|SGOT)[\s:.-]+(\d+\.?\d*)"],
}


def _clean_name(value: str) -> str:
    value = re.sub(r"\([^)]*\)", "", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip().lower()


def _load_symptom_assets() -> dict[str, Any]:
    sym = pd.read_csv(DATA_DIR / "sym_t.csv")
    dia = pd.read_csv(DATA_DIR / "dia_t.csv")
    sim = pd.read_csv(DATA_DIR / "Sddf.csv", index_col=0)
    sim.index = sim.index.astype(float).astype(int)

    lookup: dict[str, int] = {}
    for row in sym.to_dict("records"):
        sid = int(row["syd"])
        name = str(row["symptom"])
        lookup[_clean_name(name)] = sid
        lookup[name.strip().lower()] = sid

    disease_names = {int(row["did"]): str(row["diagnose"]).replace("\x0b", " / ") for row in dia.to_dict("records")}
    symptoms = [{"id": int(row["syd"]), "name": str(row["symptom"])} for row in sym.to_dict("records")]
    return {"sym": sym, "sim": sim, "lookup": lookup, "disease_names": disease_names, "symptoms": symptoms}


def _derive_risk_labels(df: pd.DataFrame) -> list[str]:
    labels = []
    for row in df.to_dict("records"):
        high = (
            row["Glucose"] > 0.72
            and (row["Cholesterol"] > 0.64 or row["LDL Cholesterol"] > 0.55)
        ) or row["Systolic Blood Pressure"] > 0.78
        moderate = (
            row["Glucose"] > 0.48
            or row["Cholesterol"] > 0.45
            or row["Systolic Blood Pressure"] > 0.55
            or row["BMI"] > 0.6
        )
        labels.append("High" if high else "Moderate" if moderate else "Low")
    return labels


def _load_blood_models() -> dict[str, Any]:
    train_path = DATA_DIR / "blood_samples_dataset.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing blood dataset: {train_path}")

    data = pd.read_csv(train_path)
    X = data[FEATURES]
    y_condition = data["Disease"].astype(str)

    condition_path = MODEL_DIR / "condition_model.joblib"
    risk_path = MODEL_DIR / "risk_model.joblib"
    
    if condition_path.exists():
        try:
            condition_bundle = joblib.load(condition_path)
            condition_model = condition_bundle.get("model", condition_bundle)
            print(f"✓ Condition model loaded successfully")
            if isinstance(condition_bundle, dict) and "metrics" in condition_bundle:
                metrics = condition_bundle["metrics"]
                print(f"  Test Accuracy: {metrics.get('accuracy', 'N/A'):.4f}" if isinstance(metrics.get("accuracy"), float) else f"  Test Accuracy: {metrics.get('accuracy', 'N/A')}")
        except Exception as exc:
            print(f"⚠ Warning: Could not load condition model, training new one: {exc}")
            condition_model = RandomForestClassifier(n_estimators=200, random_state=42)
            condition_model.fit(X, y_condition)
    else:
        print("⚠ Condition model not found, training new one...")
        condition_model = RandomForestClassifier(n_estimators=200, random_state=42)
        condition_model.fit(X, y_condition)

    if risk_path.exists():
        try:
            risk_bundle = joblib.load(risk_path)
            risk_model = risk_bundle.get("model", risk_bundle)
            print(f"✓ Risk model loaded successfully")
            if isinstance(risk_bundle, dict) and "metrics" in risk_bundle:
                metrics = risk_bundle["metrics"]
                print(f"  Test Accuracy: {metrics.get('accuracy', 'N/A'):.4f}" if isinstance(metrics.get("accuracy"), float) else f"  Test Accuracy: {metrics.get('accuracy', 'N/A')}")
        except Exception as exc:
            print(f"⚠ Warning: Could not load risk model, training new one: {exc}")
            risk_model = RandomForestClassifier(n_estimators=200, random_state=42)
            risk_model.fit(X, _derive_risk_labels(data))
    else:
        print("⚠ Risk model not found, training new one...")
        risk_model = RandomForestClassifier(n_estimators=200, random_state=42)
        risk_model.fit(X, _derive_risk_labels(data))

    means = X.mean().to_dict()
    return {"condition": condition_model, "risk": risk_model, "means": means}


symptom_assets = _load_symptom_assets()
blood_assets = _load_blood_models()


def _load_xray_model() -> Any | None:
    model_path = MODEL_DIR / "xray_model.joblib"
    if model_path.exists():
        try:
            bundle = joblib.load(model_path)
            print(f"✓ X-ray model loaded successfully")
            if "metrics" in bundle:
                metrics = bundle["metrics"]
                print(f"  Test Accuracy: {metrics.get('test_accuracy', 'N/A'):.4f}" if isinstance(metrics.get("test_accuracy"), float) else f"  Test Accuracy: {metrics.get('test_accuracy', 'N/A')}")
                print(f"  ROC AUC: {metrics.get('test_roc_auc', 'N/A'):.4f}" if isinstance(metrics.get("test_roc_auc"), float) else f"  ROC AUC: {metrics.get('test_roc_auc', 'N/A')}")
            return bundle
        except Exception as exc:
            print(f"⚠ Warning: Could not load X-ray model: {exc}")
            return None
    return None


def _load_bodypart_model() -> Any | None:
    model_path = MODEL_DIR / "bodypart_model.joblib"
    if model_path.exists():
        try:
            bundle = joblib.load(model_path)
            print(f"✓ Body-part model loaded successfully")
            if "metrics" in bundle:
                metrics = bundle["metrics"]
                print(f"  Test Accuracy: {metrics.get('test_accuracy', 'N/A'):.4f}" if isinstance(metrics.get("test_accuracy"), float) else f"  Test Accuracy: {metrics.get('test_accuracy', 'N/A')}")
            return bundle
        except Exception as exc:
            print(f"⚠ Warning: Could not load body-part model: {exc}")
            return None
    return None


xray_model = _load_xray_model()
bodypart_model = _load_bodypart_model()


def _load_bodypart_cnn() -> Any | None:
    # Attempt to load a PyTorch-based CNN body-part model (state_dict + meta joblib)
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return None

    # Accept multiple possible filenames produced by different training scripts
    candidate_state_paths = [MODEL_DIR / 'unified_bodypart_resnet18.pth', MODEL_DIR / 'unified_bodypart_resnet.pth', MODEL_DIR / 'bodypart_cnn_state.pth']
    candidate_meta_paths = [MODEL_DIR / 'unified_bodypart_meta.joblib', MODEL_DIR / 'bodypart_cnn_meta.joblib', MODEL_DIR / 'bodypart_cnn_meta.joblib']
    state_path = None
    meta_path = None
    for p in candidate_state_paths:
        if p.exists():
            state_path = p
            break
    for p in candidate_meta_paths:
        if p.exists():
            meta_path = p
            break
    if state_path is None or meta_path is None:
        return None

    meta = joblib.load(meta_path)
    labels = meta.get('labels', {})
    n_classes = max(2, len(labels))

    # If the saved state is a ResNet variant, construct ResNet18 and load
    state_name = state_path.name.lower()
    if 'resnet' in state_name or (isinstance(meta.get('kind'), str) and 'resnet' in meta.get('kind')):
        try:
            from torchvision import models
            resnet = models.resnet18(pretrained=False)
            resnet.fc = nn.Linear(resnet.fc.in_features, n_classes)
            resnet.load_state_dict(torch.load(state_path, map_location='cpu'))
            resnet.eval()
            return {'kind': 'bodypart_resnet18', 'model': resnet, 'labels': labels, 'metrics': meta.get('metrics', {})}
        except Exception as exc:
            print(f"⚠ Could not load ResNet state: {exc}")
            # fallthrough to try SimpleCNN

    # Fallback to SimpleCNN
    class SimpleCNN(nn.Module):
        def __init__(self, in_ch, n_classes):
            super().__init__()
            import torch.nn as nn
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4,4)),
                nn.Flatten(),
                nn.Linear(128*4*4, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, n_classes)
            )

        def forward(self, x):
            return self.net(x)

    in_ch = 1
    model = SimpleCNN(in_ch, n_classes)
    try:
        model.load_state_dict(torch.load(state_path, map_location='cpu'))
    except Exception as exc:
        print(f"⚠ Could not load SimpleCNN state: {exc}")
        return None
    model.eval()
    return {'kind': 'bodypart_cnn', 'model': model, 'labels': labels, 'metrics': meta.get('metrics', {})}


bodypart_cnn = _load_bodypart_cnn()


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def _match_symptom_id(name: str) -> int | None:
    cleaned = _clean_name(name)
    lookup = symptom_assets["lookup"]
    if cleaned in lookup:
        return lookup[cleaned]
    for known, sid in lookup.items():
        if cleaned and (cleaned in known or known in cleaned):
            return sid
    return None


def _predict_symptoms(names: list[str], ids: list[int], top_k: int) -> list[dict[str, Any]]:
    selected_ids = [int(x) for x in ids]
    selected_ids.extend(sid for name in names if (sid := _match_symptom_id(name)) is not None)
    selected_ids = list(dict.fromkeys(selected_ids))
    if not selected_ids:
        raise HTTPException(status_code=400, detail="No known symptoms were provided.")

    sim = symptom_assets["sim"]
    columns = [f"{sid}.0" for sid in selected_ids if f"{sid}.0" in sim.columns]
    if not columns:
        raise HTTPException(status_code=400, detail="Selected symptoms are not present in the similarity matrix.")

    scores = sim[columns].sum(axis=1).sort_values(ascending=False).head(max(1, min(top_k, 20)))
    positive = np.clip(scores.to_numpy(dtype=float), 0, None)
    if positive.sum() <= 0:
        positive = scores.to_numpy(dtype=float) - scores.min() + 1e-9
    weights = positive**2
    denom = float(weights.sum()) or 1.0

    disease_names = symptom_assets["disease_names"]
    results = []
    for did, score, weight in zip(scores.index, scores.to_numpy(dtype=float), weights):
        results.append(
            {
                "id": int(did),
                "name": disease_names.get(int(did), f"Disease {int(did)}"),
                "score": float(score),
                "pct": int(round((float(weight) / denom) * 100)),
                "probability": round((float(weight) / denom) * 100, 2),
            }
        )
    return results


def _normalise_blood_input(payload: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, float], dict[str, str]]:
    raw_params = payload.get("parameters") if isinstance(payload.get("parameters"), dict) else payload
    raw_by_feature: dict[str, float] = {}
    sources: dict[str, str] = {}

    for key, value in raw_params.items():
        feature = FRONTEND_TO_FEATURE.get(key, key)
        if feature in FEATURES and value is not None:
            try:
                raw_by_feature[feature] = float(value)
                sources[feature] = "input"
            except (TypeError, ValueError):
                pass

    normalised = {}
    raw_complete = {}
    for feature in FEATURES:
        low, high, default = REFERENCE_RANGES[feature]
        raw_value = raw_by_feature.get(feature, default)
        raw_complete[feature] = raw_value
        if feature not in sources:
            sources[feature] = "mean"
        normalised[feature] = min(max((raw_value - low) / (high - low), 0.0), 1.0)

    return pd.DataFrame([[normalised[f] for f in FEATURES]], columns=FEATURES), raw_complete, sources


def _blood_recommendations(raw: dict[str, float], condition: str, risk: str) -> list[str]:
    recs = []
    if raw["Glucose"] > 126:
        recs.append("Consult an endocrinologist for blood sugar management.")
    if raw["Cholesterol"] > 200 or raw["LDL Cholesterol"] > 130:
        recs.append("Consider dietary changes and a lipid panel follow-up.")
    if raw["Systolic Blood Pressure"] > 140:
        recs.append("Monitor blood pressure regularly; discuss with a cardiologist.")
    if raw["Hemoglobin"] < 12:
        recs.append("Iron studies and haematology referral may be warranted.")
    if risk == "High":
        recs.append("High risk profile detected; schedule a clinician review promptly.")
    if not recs:
        recs.append("Parameters appear within normal range. Maintain healthy lifestyle and regular check-ups.")
    return recs


def _xray_image_features(content: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        return extract_xray_feature_frame(content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}") from exc


def _predict_xray(features: pd.DataFrame) -> tuple[str, float | None, dict[str, Any]]:
    if isinstance(xray_model, dict):
        classifier = xray_model["classifier"]
        labels = xray_model.get("labels", {})
        prediction = int(classifier.predict(features)[0])
        diagnosis = str(labels.get(prediction, prediction))
        confidence = None
        if hasattr(classifier, "predict_proba"):
            confidence = round(float(np.max(classifier.predict_proba(features)[0])) * 100, 2)
        return diagnosis, confidence, xray_model.get("metrics", {})

    prediction = xray_model.predict(features)[0]
    diagnosis = str(prediction)
    confidence = None
    if hasattr(xray_model, "predict_proba"):
        confidence = round(float(np.max(xray_model.predict_proba(features)[0])) * 100, 2)
    return diagnosis, confidence, {}


def _surgery_guidance(label: str, confidence: float | None) -> str:
    lowered = label.lower()
    urgent_terms = ["fracture", "dislocation", "pneumothorax", "hemothorax", "rupture", "severe", "trauma"]
    possible_terms = ["opacity", "mass", "effusion", "consolidation", "abnormal"]
    if any(term in lowered for term in urgent_terms):
        return "Urgent specialist review is recommended; surgery or a procedure may be considered depending on clinical examination and radiologist confirmation."
    if any(term in lowered for term in possible_terms):
        return "Surgery is not determined by this model. Arrange radiologist/clinician review to decide whether treatment, procedure, or follow-up imaging is needed."
    if confidence is not None and confidence < 60:
        return "Low confidence result; do not use this to decide surgery. A clinician/radiologist should review the X-ray."
    return "No immediate surgical indication is suggested by the model output, but only a qualified clinician can decide."


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "symptoms": len(symptom_assets["symptoms"]),
        "blood_features": len(FEATURES),
        "models": {
            "symptom_recommender": True,
            "blood_condition_model": True,
            "blood_risk_model": True,
            "xray_model": xray_model is not None,
            "bodypart_model": bodypart_model is not None,
        },
    }


@app.get("/symptoms")
def symptoms() -> list[dict[str, Any]]:
    return symptom_assets["symptoms"]


@app.post("/predict")
def predict_symptoms(request: SymptomRequest) -> dict[str, Any]:
    results = _predict_symptoms(request.symptoms or [], request.symptom_ids or [], request.top_k)
    return {"results": results}


@app.post("/analyze-blood-report")
def analyze_blood_report(request: BloodRequest) -> dict[str, Any]:
    payload = request.model_dump(exclude_none=True)
    payload.update(request.model_extra or {})
    X, raw, sources = _normalise_blood_input(payload)

    condition_model = blood_assets["condition"]
    risk_model = blood_assets["risk"]
    condition = str(condition_model.predict(X)[0])
    risk = str(risk_model.predict(X)[0])

    condition_conf = None
    risk_conf = None
    if hasattr(condition_model, "predict_proba"):
        condition_conf = round(float(np.max(condition_model.predict_proba(X)[0])) * 100, 2)
    if hasattr(risk_model, "predict_proba"):
        risk_conf = round(float(np.max(risk_model.predict_proba(X)[0])) * 100, 2)

    return {
        "current_condition": condition,
        "future_5yr_risk": risk,
        "condition_confidence": condition_conf,
        "risk_confidence": risk_conf,
        "parameters": raw,
        "sources": sources,
        "recommendations": _blood_recommendations(raw, condition, risk),
    }


@app.post("/parse-pdf")
async def parse_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    if file.content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    try:
        from PyPDF2 import PdfReader
        import io

        content = await file.read()
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc

    compact = re.sub(r"\s+", " ", text)
    found: dict[str, float] = {}
    for key, patterns in PDF_PATTERNS.items():
        for pattern in patterns:
            match = re.search(pattern, compact, flags=re.IGNORECASE)
            if match:
                found[key] = float(match.group(1).replace(",", ""))
                break

    core = {"hemoglobin", "wbc", "rbc", "platelets", "glucose", "cholesterol", "triglycerides", "hdl", "ldl", "systolicBP", "diastolicBP", "heartRate"}
    return {
        "parameters": found,
        "found_core": len(core.intersection(found)),
        "partial_report": len(core.intersection(found)) < 3,
    }


@app.post("/analyze-xray")
async def analyze_xray(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an X-ray image file such as JPG or PNG.")

    content = await file.read()

    # Build a raw image vector for body-part classification (if available)
    body_part = None
    body_confidence = None
    try:
        _, resized = load_grayscale_image(content, size=XRAY_IMAGE_SIZE)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        flat = arr.ravel().reshape(1, -1)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}") from exc

    # Prefer the PyTorch CNN if available
    if 'bodypart_cnn' in globals() and bodypart_cnn is not None:
        try:
            import torch
            import torchvision.transforms as T
            from PIL import Image
            import io

            model_entry = bodypart_cnn
            model = model_entry.get('model') if isinstance(model_entry, dict) else model_entry
            labels_map = model_entry.get('labels', {}) if isinstance(model_entry, dict) else {}
            inv_labels = {v: k for k, v in labels_map.items()} if labels_map else {}

            img = Image.open(io.BytesIO(content)).convert('RGB')
            transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
            inp = transform(img).unsqueeze(0)
            model = model.cpu()
            model.eval()
            with torch.no_grad():
                out = model(inp)
                probs = torch.softmax(out, dim=1).cpu().numpy()[0]
                pred = int(probs.argmax())
                conf = float(probs[pred]) * 100.0
            body_part = inv_labels.get(pred, str(pred))
            body_confidence = round(conf, 2)
        except Exception:
            body_part = None
            body_confidence = None
    elif bodypart_model is not None:
        try:
            classifier = bodypart_model["classifier"] if isinstance(bodypart_model, dict) else bodypart_model
            pred = int(classifier.predict(flat)[0])
            labels = bodypart_model.get("labels", {}) if isinstance(bodypart_model, dict) else {}
            body_part = str(labels.get(pred, pred))
            if hasattr(classifier, "predict_proba"):
                body_confidence = round(float(np.max(classifier.predict_proba(flat)[0])) * 100, 2)
        except Exception:
            body_part = None
            body_confidence = None

    # Extract engineered features (existing pipeline) for diagnostic model
    features, image_info = _xray_image_features(content)

    # If body-part detected and it's not chest/lung/heart, or detection is uncertain, skip pneumonia model
    # Safety gate: require a higher body-part confidence and stricter X-ray-like heuristics
    BODYPART_CONF_THRESHOLD = 90.0  # percent (raised to reduce false positives)
    EDGE_MEAN_THRESHOLD = 0.04

    is_chest = False
    if body_part:
        lowered = body_part.lower()
        chest_terms = ["lung", "lung-left", "lung-right", "lung left", "lung right", "chest", "heart"]
        conf_ok = (body_confidence is not None and body_confidence >= BODYPART_CONF_THRESHOLD)
        edge_mean = float(image_info.get("edge_mean", 0.0)) if image_info else 0.0
        # basic aspect ratio check: many chest X-rays are roughly square to slightly rectangular
        width = float(image_info.get("width", 0.0)) if image_info else 0.0
        height = float(image_info.get("height", 1.0)) if image_info else 1.0
        aspect = width / max(height, 1.0) if height > 0 else 0.0
        aspect_ok = 0.5 <= aspect <= 2.0
        is_xray_like = edge_mean >= EDGE_MEAN_THRESHOLD and aspect_ok

        if any(t in lowered for t in chest_terms) and conf_ok and is_xray_like:
            is_chest = True
        else:
            is_chest = False

    if not is_chest:
        # Provide informative reason when detection is skipped
        reason = "no_bodypart_detected"
        if body_part:
            if body_confidence is None or body_confidence < BODYPART_CONF_THRESHOLD:
                reason = "low_bodypart_confidence"
            elif image_info and float(image_info.get("edge_mean", 0.0)) < EDGE_MEAN_THRESHOLD:
                reason = "image_not_xray_like"
            else:
                reason = "aspect_ratio_mismatch"
        return {
            "status": "ok",
            "diagnosis": "not_chest_xray" if body_part else "unknown_bodypart",
            "body_part": body_part,
            "body_part_confidence": body_confidence,
            "reason": reason,
            "message": "Pneumonia classifier skipped: body-part detection uncertain or image not identified as chest X-ray.",
            "image_info": image_info,
        }

    # Proceed with pneumonia / chest X-ray diagnostic model
    if xray_model is None:
        return {
            "status": "model_not_loaded",
            "diagnosis": "X-ray model not loaded",
            "body_part": body_part,
            "body_part_confidence": body_confidence,
            "confidence": None,
            "surgery_recommendation": "Cannot assess surgical need until a trained X-ray model is added.",
            "suggestions": [
                "Add your trained X-ray model as models/xray_model.joblib, then restart FastAPI.",
                "The uploaded image was readable, but no diagnostic model is currently available.",
                "For real X-rays, obtain review by a qualified radiologist or clinician.",
            ],
            "image_info": image_info,
        }

    try:
        diagnosis, confidence, metrics = _predict_xray(features)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"X-ray model could not process extracted image features: {exc}",
        ) from exc

    return {
        "status": "ok",
        "diagnosis": diagnosis,
        "confidence": confidence,
        "body_part": body_part,
        "body_part_confidence": body_confidence,
        "surgery_recommendation": _surgery_guidance(diagnosis, confidence),
        "suggestions": [
            "Use this only as a screening aid, not a final diagnosis.",
            "Correlate the result with symptoms, physical examination, and radiologist report.",
            "Seek urgent care for severe pain, breathing difficulty, deformity, trauma, or neurological symptoms.",
        ],
        "image_info": image_info,
        "model_metrics": metrics,
    }


@app.post("/integrated-diagnosis")
async def integrated_diagnosis(request: IntegratedDiagnosisRequest) -> dict[str, Any]:
    """
    Comprehensive diagnosis using all three models together:
    1. Symptom-based disease prediction
    2. Blood report analysis for condition & risk
    3. X-ray analysis (if provided)
    
    Returns integrated diagnosis with confidence levels and recommendations.
    """
    results = {
        "timestamp": str(pd.Timestamp.now()),
        "patient_info": {
            "age": request.patient_age,
            "gender": request.patient_gender,
            "clinical_notes": request.clinical_notes,
        },
        "symptom_analysis": None,
        "blood_analysis": None,
        "xray_analysis": None,
        "integrated_summary": None,
    }
    
    # 1. SYMPTOM ANALYSIS
    if request.symptoms or request.symptom_ids:
        try:
            symptom_results = _predict_symptoms(
                request.symptoms or [],
                request.symptom_ids or [],
                top_k=5
            )
            results["symptom_analysis"] = {
                "status": "ok",
                "diseases": symptom_results,
                "top_disease": symptom_results[0]["name"] if symptom_results else None,
                "top_confidence": symptom_results[0]["pct"] if symptom_results else 0,
            }
        except Exception as exc:
            results["symptom_analysis"] = {
                "status": "error",
                "error": str(exc),
            }
    
    # 2. BLOOD ANALYSIS
    if request.blood_parameters:
        try:
            blood_payload = {"parameters": request.blood_parameters}
            X, raw, sources = _normalise_blood_input(blood_payload)
            
            condition_model = blood_assets["condition"]
            risk_model = blood_assets["risk"]
            condition = str(condition_model.predict(X)[0])
            risk = str(risk_model.predict(X)[0])
            
            condition_conf = None
            risk_conf = None
            if hasattr(condition_model, "predict_proba"):
                condition_conf = round(float(np.max(condition_model.predict_proba(X)[0])) * 100, 2)
            if hasattr(risk_model, "predict_proba"):
                risk_conf = round(float(np.max(risk_model.predict_proba(X)[0])) * 100, 2)
            
            results["blood_analysis"] = {
                "status": "ok",
                "current_condition": condition,
                "condition_confidence": condition_conf,
                "future_5yr_risk": risk,
                "risk_confidence": risk_conf,
                "parameters_analyzed": len([k for k, v in raw.items() if v is not None]),
                "recommendations": _blood_recommendations(raw, condition, risk),
            }
        except Exception as exc:
            results["blood_analysis"] = {
                "status": "error",
                "error": str(exc),
            }
    
    # 3. INTEGRATED SUMMARY
    results["integrated_summary"] = _generate_integrated_summary(
        results["symptom_analysis"],
        results["blood_analysis"],
        results["xray_analysis"],
        request.patient_age,
        request.patient_gender,
    )
    
    return results


def _generate_integrated_summary(
    symptom_analysis: dict | None,
    blood_analysis: dict | None,
    xray_analysis: dict | None,
    patient_age: int | None,
    patient_gender: str | None,
) -> dict[str, Any]:
    """Generate integrated diagnosis summary from all models."""
    
    summary = {
        "primary_concerns": [],
        "confidence_level": "Low",
        "risk_assessment": "Unknown",
        "urgent_action_needed": False,
        "recommendations": [],
        "next_steps": [],
    }
    
    # Collect all concerns and confidence levels
    confidences = []
    
    # From symptoms
    if symptom_analysis and symptom_analysis["status"] == "ok":
        top_disease = symptom_analysis.get("top_disease")
        top_conf = symptom_analysis.get("top_confidence", 0)
        if top_disease:
            summary["primary_concerns"].append(f"Symptoms suggest: {top_disease} ({top_conf}%)")
            confidences.append(top_conf)
    
    # From blood
    if blood_analysis and blood_analysis["status"] == "ok":
        condition = blood_analysis.get("current_condition")
        risk = blood_analysis.get("future_5yr_risk")
        if condition:
            summary["primary_concerns"].append(f"Blood analysis indicates: {condition}")
        if risk:
            summary["risk_assessment"] = risk
        summary["recommendations"].extend(blood_analysis.get("recommendations", []))
    
    # From X-ray
    if xray_analysis and xray_analysis["status"] == "ok":
        diagnosis = xray_analysis.get("diagnosis")
        conf = xray_analysis.get("confidence")
        if diagnosis:
            summary["primary_concerns"].append(f"X-ray shows: {diagnosis} ({conf}% confidence)")
            if conf:
                confidences.append(conf)
        
        surgery_rec = xray_analysis.get("surgery_recommendation")
        if surgery_rec:
            summary["recommendations"].append(f"Surgical consideration: {surgery_rec}")
        
        # Check for urgent findings
        if diagnosis and any(term in str(diagnosis).lower() for term in 
            ["fracture", "dislocation", "pneumothorax", "hemorrhage", "rupture", "severe", "trauma"]):
            summary["urgent_action_needed"] = True
    
    # Overall confidence level
    if confidences:
        avg_confidence = np.mean(confidences)
        if avg_confidence >= 80:
            summary["confidence_level"] = "High"
        elif avg_confidence >= 60:
            summary["confidence_level"] = "Moderate"
        else:
            summary["confidence_level"] = "Low"
    
    # Standard recommendations
    if not summary["recommendations"]:
        summary["recommendations"].append("All analyzed parameters appear within normal ranges.")
    
    # Next steps based on age and findings
    if patient_age and patient_age > 50:
        summary["next_steps"].append("Annual health screening recommended due to age.")
    
    summary["next_steps"].extend([
        "Schedule appointment with healthcare provider for comprehensive evaluation.",
        "Bring all lab reports and imaging results to your appointment.",
        "Do not delay if experiencing severe symptoms: seek emergency care.",
        "This analysis is a screening tool only; not a medical diagnosis.",
    ])
    
    return summary
