"""
Configuration settings for the Multimodal Sleep Staging Project.
"""

import os
from pathlib import Path

# Root directory for the project. Can be overridden for cloud deployment.
BASE_DIR = Path(os.getenv("BASE_DIR", Path(__file__).resolve().parent))

# Paths for raw, preprocessed, features, and selection directories
DATA_DIR = BASE_DIR / "data" / "ISRUC_S3"
RAW_DIR = DATA_DIR / "RawData" / "ISRUC-Sleep-III"
PREPROCESSED_DIR = DATA_DIR / "preprocessed"
FEATURES_DIR = DATA_DIR / "features"
FEATURES_CSV_DIR = BASE_DIR / "features_csv"
MODEL_DIR = BASE_DIR / "models"
SELECTION_DIR = DATA_DIR / "selection"
DASHBOARD_PATH = BASE_DIR / "neuro_sleep_dashboard.html"
EDF_PATH = RAW_DIR / "1" / "1.edf"

# Ensure directories exist when required by the app
MODEL_DIR.mkdir(parents=True, exist_ok=True)
FEATURES_CSV_DIR.mkdir(parents=True, exist_ok=True)

# Constants
SFREQ = 200.0  # Sampling frequency in Hz
EEG_CHANNELS = ['F3-A2', 'C3-A2', 'O1-A2', 'F4-A1', 'C4-A1', 'O2-A1']
ECG_CHANNEL = 'X2'
EPOCH_SEC = 30
EPOCH_SAMPLES = int(SFREQ * EPOCH_SEC)  # 6000 samples
EEG_CHANNELS_COUNT = len(EEG_CHANNELS)
