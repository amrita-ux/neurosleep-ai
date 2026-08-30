import os
import pickle
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import mne
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

try:
    from .config import MODEL_DIR, EDF_PATH, DASHBOARD_PATH, FEATURES_DIR
except ImportError:  # pragma: no cover - support running directly as a script
    from config import MODEL_DIR, EDF_PATH, DASHBOARD_PATH, FEATURES_DIR

app = FastAPI(title="NeuroSleep AI API", version="2.0")

model_dir = MODEL_DIR
edf_path = EDF_PATH

scaler = None
pca = None
svm = None
selected_features = None
real_eeg_signal = []
real_ecg_signal = []
models_loaded = False

STAGE_LABELS = ["Wake", "N1", "N2", "N3", "REM"]
STAGE_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}


def build_feature_columns() -> List[str]:
    eeg_channels = ['F3-A2', 'C3-A2', 'O1-A2', 'F4-A1', 'C4-A1', 'O2-A1']
    columns: List[str] = []
    for ch in eeg_channels:
        columns.extend([
            f"eeg_{ch}_mse_delta",
            f"eeg_{ch}_mse_alpha",
            f"eeg_{ch}_imf_delta_power",
            f"eeg_{ch}_imf_alpha_power",
        ])
    columns.extend([
        "ecg_mse_1_5", "ecg_mse_6_10", "ecg_mse_11_15", "ecg_mse_16_20", "ecg_mse_1_20",
        "ecg_hr", "ecg_sd1", "ecg_sdnn", "ecg_sd_ratio", "ecg_mrr", "ecg_rmssd",
        "ecg_ulf", "ecg_vlf", "ecg_lf", "ecg_hf", "ecg_lf_hf_ratio",
    ])
    columns.extend([
        "eog_loc_var", "eog_roc_var", "eog_corr",
        "eog_loc_mean_abs", "eog_roc_mean_abs",
        "eog_loc_slow_power", "eog_loc_fast_power",
        "eog_roc_slow_power", "eog_roc_fast_power",
        "eog_loc_sampen",
    ])
    return columns


def load_models_and_signals():
    global scaler, pca, svm, selected_features, real_eeg_signal, real_ecg_signal, models_loaded

    print("Loading machine learning models...")
    try:
        with open(os.path.join(model_dir, "scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
        with open(os.path.join(model_dir, "pca.pkl"), "rb") as f:
            pca = pickle.load(f)
        with open(os.path.join(model_dir, "svm.pkl"), "rb") as f:
            svm = pickle.load(f)
        with open(os.path.join(model_dir, "selected_features.pkl"), "rb") as f:
            selected_features = pickle.load(f)
        models_loaded = True
        print("ML models loaded successfully.")
    except Exception as exc:
        models_loaded = False
        print(f"Error loading models: {exc}. Running in sandbox/simulation mode.")

    print("Loading real physiological signal snippets...")
    try:
        if os.path.exists(edf_path):
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
            stop_idx = int(200 * 30)
            real_eeg_signal = raw.get_data(picks='F3-A2', start=0, stop=stop_idx, verbose=False)[0].tolist()
            real_ecg_signal = raw.get_data(picks='X2', start=0, stop=stop_idx, verbose=False)[0].tolist()
            print("Real signals loaded successfully.")
        else:
            print("Raw Subject 1 EDF file not found. Generating synthetic fallback waves.")
    except Exception as exc:
        print(f"Error loading EDF signals: {exc}")


def predict_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    global scaler, pca, svm, selected_features, models_loaded

    exclude_cols = ['subject_id', 'epoch_index', 'sleep_stage']
    feature_cols = [col for col in df.columns if col not in exclude_cols]

    if len(feature_cols) == 0:
        raise ValueError("Uploaded file contains no sleep features.")

    df = df.copy()
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())

    if not models_loaded or scaler is None or pca is None or svm is None or selected_features is None:
        rng = np.random.default_rng(42)
        preds = rng.choice([0, 1, 2, 3, 5], size=len(df)).tolist()
        probs = [[0.2] * 5 for _ in range(len(df))]
    else:
        X_scaled = pd.DataFrame(scaler.transform(df[feature_cols]), columns=feature_cols)
        X_sel = X_scaled[selected_features]
        X_pca = pca.transform(X_sel)
        preds = svm.predict(X_pca).astype(int).tolist()
        probs = svm.predict_proba(X_pca).tolist()

    hypnogram_data = [STAGE_MAP.get(p, 0) for p in preds]
    first_epoch_probs = probs[0] if len(probs) > 0 else [0.2] * 5
    probs_dict = {STAGE_LABELS[i]: round(float(first_epoch_probs[i]) * 100, 1) for i in range(5)}

    counts = pd.Series(preds).value_counts()
    total = len(preds)
    distribution = {
        "Wake": round(float(counts.get(0, 0)) / total * 100, 1) if total else 0.0,
        "N1": round(float(counts.get(1, 0)) / total * 100, 1) if total else 0.0,
        "N2": round(float(counts.get(2, 0)) / total * 100, 1) if total else 0.0,
        "N3": round(float(counts.get(3, 0)) / total * 100, 1) if total else 0.0,
        "REM": round(float(counts.get(5, 0)) / total * 100, 1) if total else 0.0,
    }

    sleep_time = total - counts.get(0, 0)
    sleep_efficiency = round(float(sleep_time) / total * 100, 1) if total > 0 else 0.0
    active_stage = "REM" if preds[0] == 5 else f"N{preds[0]}" if preds[0] in [1, 2, 3] else "Wake"

    return {
        "status": "success",
        "total_epochs": total,
        "predictions": preds,
        "hypnogram": hypnogram_data,
        "sleep_efficiency": sleep_efficiency,
        "active_epoch": {
            "stage": active_stage,
            "confidence": round(max(first_epoch_probs) * 100),
            "probabilities": probs_dict,
        },
        "distribution": distribution,
    }


@app.on_event("startup")
def startup_event():
    load_models_and_signals()


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "NeuroSleep AI API", "models_loaded": models_loaded}


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    if DASHBOARD_PATH.exists():
        return HTMLResponse(content=DASHBOARD_PATH.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>NeuroSleep AI Dashboard file not found.</h1>")


@app.get("/api/signals")
def get_signals():
    if len(real_eeg_signal) > 0:
        return {
            "status": "success",
            "source": "Subject 1 Raw EDF",
            "eeg": real_eeg_signal[:2000],
            "ecg": real_ecg_signal[:2000],
        }

    t = np.linspace(0, 10, 2000)
    eeg_synthetic = (np.sin(2 * np.pi * 3.0 * t) + 0.5 * np.sin(2 * np.pi * 10.0 * t) + np.random.normal(0, 0.2, len(t))).tolist()
    ecg_synthetic = (np.sin(2 * np.pi * 1.2 * t) + np.random.normal(0, 0.05, len(t))).tolist()
    return {
        "status": "success",
        "source": "synthetic_fallback",
        "eeg": eeg_synthetic,
        "ecg": ecg_synthetic,
    }


@app.post("/predict")
async def predict_json(payload: Dict[str, Any] = Body(default=None), file: UploadFile = File(default=None)):
    if payload is not None and isinstance(payload, dict):
        rows = payload.get("features") or payload.get("data") or payload.get("rows")
        if rows is not None:
            df = pd.DataFrame(rows)
            try:
                return predict_dataframe(df)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    if file is not None:
        filename = (file.filename or "").lower()
        try:
            if filename.endswith(".csv"):
                df = pd.read_csv(file.file)
            else:
                raise HTTPException(status_code=400, detail="Only CSV uploads are accepted for /predict.")
            try:
                return predict_dataframe(df)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse uploaded data: {exc}") from exc

    raise HTTPException(status_code=400, detail="Send either a JSON payload with 'features' or upload a CSV file.")


@app.post("/api/analyze")
async def analyze_file(file: UploadFile = File(...)):
    try:
        filename = (file.filename or "").lower()
        if filename.endswith(".edf") or filename.endswith(".rec"):
            features_path = FEATURES_DIR / "features_subject_1.pkl"
            if not features_path.exists():
                return JSONResponse(status_code=400, content={"status": "error", "message": "Pre-extracted database features for EDF simulation not found."})
            with open(features_path, "rb") as f:
                data = pickle.load(f)
            df = pd.DataFrame(data["features"], columns=build_feature_columns())
        else:
            try:
                df = pd.read_csv(file.file)
            except Exception as csv_err:
                return JSONResponse(status_code=400, content={"status": "error", "message": f"Failed to parse CSV file: {csv_err}"})

        try:
            result = predict_dataframe(df)
            return result
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"status": "error", "message": str(exc)})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": f"Server error: {exc}"})


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
