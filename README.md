# 🧠 NeuroSleep AI

### Multimodal EEG + ECG Based Automated Sleep Stage Classification

NeuroSleep AI is a machine learning based sleep staging system that uses **EEG and ECG physiological signals** to automatically classify sleep stages. The project combines signal preprocessing, multimodal feature extraction, feature selection, machine learning, and an interactive dashboard into an end-to-end sleep analysis pipeline.

The system is designed around the **ISRUC-S3 sleep dataset** and explores the use of multimodal physiological features for automated sleep stage classification.

---

## 🚀 Project Overview

Manual sleep staging, also known as **polysomnography (PSG) scoring**, requires trained sleep experts to examine physiological signals and assign sleep-stage labels to each epoch.

NeuroSleep AI aims to automate this process using machine learning.

The pipeline consists of:

```text
EEG + ECG Signals
        ↓
Signal Preprocessing
        ↓
Feature Extraction
        ↓
Feature Selection
        ↓
Machine Learning Model
        ↓
Sleep Stage Prediction
        ↓
Interactive Dashboard
```

The project focuses on the five standard sleep stages:

* **Wake (W)**
* **N1**
* **N2**
* **N3**
* **REM**

---

## ✨ Key Features

* 🧠 **Multimodal physiological signal analysis**

  * EEG
  * ECG

* 🔬 **Signal preprocessing and feature engineering**

  * Physiological signal preprocessing
  * Statistical features
  * Frequency-domain features
  * EEG and ECG derived features

* 🎯 **Feature selection**

  * Feature reduction and selection for improving model efficiency

* 🤖 **Machine learning based sleep staging**

  * Automated classification of sleep stages
  * Cross-validation based evaluation

* 📊 **Interactive sleep analysis dashboard**

  * Sleep-stage predictions
  * Signal/feature visualization
  * Model-based sleep analysis

* 📄 **Research-oriented implementation**

  * Based on the ISRUC-S3 dataset
  * Includes research documentation and presentation material

---

## 🗂️ Dataset

This project uses the **ISRUC-S3 Sleep Dataset**, a publicly available sleep research dataset containing polysomnographic recordings.

The repository contains the dataset structure under:

```text
data/
└── ISRUC_S3/
```

The dataset includes physiological recordings that can be processed to extract information relevant to sleep-stage classification.

> **Note:** Dataset files may be subject to the original dataset's terms of use. Refer to the original dataset source before redistributing the raw data.

---

## 🧪 Methodology

### 1. Data Preprocessing

Raw physiological signals are processed before feature extraction.

The preprocessing pipeline includes operations such as:

* Signal cleaning
* Handling signal segments
* Epoch preparation
* Normalization/scaling where required
* Preparation of model-ready feature data

Implementation:

```text
preprocess.py
```

---

### 2. Feature Extraction

Relevant physiological characteristics are extracted from EEG and ECG signals.

The feature extraction pipeline includes time-domain and frequency-domain characteristics that can help distinguish different sleep stages.

Implementation:

```text
features_extraction.py
```

---

### 3. Feature Selection

Feature selection is performed to reduce unnecessary or redundant features and improve the learning pipeline.

Implementation:

```text
feature_selection.py
```

---

### 4. Model Training

Machine learning models are trained using the extracted and selected features.

The repository contains separate scripts for:

```text
train.py
train_kfold.py
train_and_save_model.py
```

The training pipeline supports model evaluation and saving trained models for later inference.

---

## 📊 Model Evaluation

The project evaluates the classification system using standard machine learning metrics.

Key evaluation metrics include:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix
* Cross-validation performance

Particular attention is given to **F1-score**, since sleep-stage datasets can contain class imbalance and some stages, especially N1 and REM, can be more difficult to classify.

---

## 🖥️ Interactive Dashboard

NeuroSleep AI includes an interactive dashboard for visualizing sleep-stage predictions and analysis.

Main dashboard:

```text
neuro_sleep_dashboard.html
```

The dashboard provides a user-facing interface for exploring the output of the sleep staging pipeline.

---

## 🏗️ Project Structure

```text
neurosleep-ai/
│
├── data/
│   └── ISRUC_S3/
│
├── models/
│   └── trained models
│
├── config.py
│
├── preprocess.py
├── features_extraction.py
├── feature_selection.py
│
├── train.py
├── train_kfold.py
├── train_and_save_model.py
│
├── convert_features_to_csv.py
├── download_data.py
├── download_data_mega.py
│
├── main.py
├── run_project.py
│
├── neuro_sleep_dashboard.html
│
├── research_paper.md
├── sleep_staging_presentation.pptx
│
├── requirements.txt
│
└── README.md
```

---

## ⚙️ Tech Stack

### Programming

* Python
* R

### Machine Learning & Data Science

* NumPy
* Pandas
* Scikit-learn
* SciPy
* Matplotlib

### Signal Processing

* EEG signal processing
* ECG signal processing
* Time-domain analysis
* Frequency-domain analysis

### Application

* Python-based ML pipeline
* HTML/CSS/JavaScript dashboard

### Development

* Git
* GitHub

---

## 🔧 Installation

Clone the repository:

```bash
git clone https://github.com/amrita-ux/neurosleep-ai.git

cd neurosleep-ai
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on Linux/macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

The complete pipeline can be executed using:

```bash
python run_project.py
```

Individual stages can also be executed separately.

### Preprocessing

```bash
python preprocess.py
```

### Feature Extraction

```bash
python features_extraction.py
```

### Feature Selection

```bash
python feature_selection.py
```

### Model Training

```bash
python train.py
```

### K-Fold Evaluation

```bash
python train_kfold.py
```

### Save Trained Model

```bash
python train_and_save_model.py
```

---

## 📚 Research Component

This project also includes a research component investigating the effectiveness of combining **EEG and ECG derived features** for automated sleep-stage classification.

Supporting research material is available in:

```text
research_paper.md
```

A presentation describing the project is also included:

```text
sleep_staging_presentation.pptx
```

---

## 🔬 Research Motivation

EEG provides information about brain activity and is highly relevant for distinguishing sleep stages, while ECG provides complementary cardiovascular information.

Combining both modalities can potentially provide a richer representation of physiological changes occurring during different sleep stages.

The project therefore explores a **multimodal machine learning approach** rather than relying exclusively on a single physiological signal.

---

## 📈 Future Improvements

Potential directions for extending NeuroSleep AI include:

* Deep learning based sleep staging
* CNN/LSTM and Transformer architectures
* End-to-end learning directly from raw physiological signals
* More advanced multimodal fusion strategies
* Explainable AI for sleep-stage predictions
* Subject-independent evaluation
* Real-time sleep-stage prediction
* Integration with wearable physiological sensors
* Improved handling of class imbalance
* Deployment as a cloud-based sleep analysis service

---

## 👩‍💻 Project Status

**Status:** Active research and development

NeuroSleep AI is being developed as an applied machine learning and biomedical signal-processing project, combining research experimentation with an end-to-end software implementation.

---

## 📄 License

This project is intended for educational and research purposes.

Please refer to the original ISRUC-S3 dataset licensing and usage conditions before using or redistributing the dataset.

---

## ⭐ Acknowledgements

This project uses the **ISRUC-S3 Sleep Dataset** for sleep-stage classification research.

The project is inspired by research on automated sleep staging using multimodal physiological signals, particularly EEG and ECG.
