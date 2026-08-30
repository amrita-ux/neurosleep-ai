# A Tri-Modal Sleep Staging Framework Combining Multiscale Entropy, Empirical Mode Decomposition, and EOG Dynamics

**Author**: [Your Name/Internship Details]  
**Affiliation**: [Your University/Organization]

---

## Abstract
Accurate sleep staging is crucial for diagnosing sleep disorders and assessing overall physiological health. While traditional polysomnography (PSG) relies on manual scoring by sleep experts—a process that is time-consuming and subjective—recent automatic classification efforts have turned to deep learning, which often suffers from high computational cost and lack of interpretability. In this study, we propose a lightweight, interpretable, tri-modal sleep staging framework that integrates electroencephalogram (EEG), electrocardiogram (ECG), and electrooculogram (EOG) signals. We extract nonlinear dynamical features from EEG (Multiscale Entropy and Empirical Mode Decomposition envelope power) and heart rate variability (HRV) metrics from ECG. Crucially, we introduce EOG dynamics—specifically the out-of-phase correlation between left and right eye movements—to drastically improve the detection of the Rapid Eye Movement (REM) sleep stage. Feature selection is performed using the Minimum Redundancy Maximum Relevance (mRMR) algorithm, followed by Principal Component Analysis (PCA) for compression. Evaluated on the public ISRUC-Sleep Subgroup III dataset, our Support Vector Machine (SVM) classifier achieves an accuracy of **80.87%** under 10-fold cross-validation, and **73.93%** under a strict subject-independent (Leave-One-Subject-Out) validation scheme. These results demonstrate that combining brain, heart, and eye dynamics provides a highly accurate, explainable, and resource-efficient solution suitable for next-generation clinical and wearable sleep monitoring devices.

---

## 1. Introduction
Sleep is a vital physiological process essential for cognitive recovery, metabolic regulation, and immune support. Sleep architecture is clinically evaluated by partitioning full-night polysomnography (PSG) recordings into 30-second epochs and classifying them into five stages according to the American Academy of Sleep Medicine (AASM) guidelines: Wake (W), Non-Rapid Eye Movement stages (N1, N2, N3), and Rapid Eye Movement (REM) sleep.

Historically, sleep staging is performed manually by clinical physiologists. This manual scoring is labor-intensive, takes hours per patient, and has an inter-scorer agreement rate of only 80-85%. Consequently, automatic sleep staging algorithms have been widely researched. 

Recently, deep neural networks (CNNs, RNNs, Transformers) have achieved state-of-the-art results. However, their clinical adoption remains limited due to:
1. **Explainability Barriers**: Medical professionals require physiological justifications (e.g., specific wave frequencies or heart rate metrics) for clinical decisions.
2. **Computational Demands**: Heavy deep learning models require powerful GPUs, making them impractical for low-power consumer wearables or battery-operated home sleep testing devices.

To address these limitations, this paper proposes a lightweight, features-based, tri-modal approach combining EEG, ECG, and EOG. EEG provides direct brain activity, ECG captures cardiac autonomic changes regulated by the autonomic nervous system during sleep, and EOG tracks rapid eye movements which are the primary biomarker of REM sleep.

---

## 2. Methodology

### 2.1 Preprocessing and Consensus Alignment
The raw signals are sourced from the public **ISRUC-Sleep (Group III)** database containing 10 healthy subjects. 
* **EEG Filtering**: Channels (`F3-A2`, `C3-A2`, `O1-A2`, `F4-A1`, `C4-A1`, `O2-A1`) are filtered using a 0.5–40 Hz bandpass filter to eliminate muscle noise and baseline wander.
* **EOG Filtering**: Left (`LOC-A2`) and right (`ROC-A1`) eye signals are bandpass filtered between 0.5 and 15 Hz to isolate slow and rapid eye movements.
* **ECG Processing**: The `X2` ECG channel is processed using a QRS detector to locate R-peaks. The resulting RR intervals are filtered for outliers using a 21-point moving median window.
* **Consensus Alignment**: To ensure highly accurate training labels, we align the sleep stages scored independently by two clinical experts. Epochs where the experts disagree are discarded.

### 2.2 Feature Extraction (50 Features Total)
Every 30-second epoch is converted into a 50-dimensional feature vector:

1. **EEG Features (24 features)**: 
   * *Multiscale Entropy (MSE)*: Computed across scale factors. The area under the sample entropy curve is integrated for the Delta (0.5–4 Hz) and Alpha (8–13 Hz) bands.
   * *Empirical Mode Decomposition (EMD)*: The EEG is decomposed into Intrinsic Mode Functions (IMFs). The average envelope power of the IMFs peaking in the Delta and Alpha frequency bands is calculated using the Hilbert-Welch method.
2. **ECG Features (16 features)**:
   * *Time-Domain HRV*: HR, Mean RR, SDNN, RMSSD, and Poincaré plot metrics ($SD_1$, $SD_2$, and $SD_1/SD_2$ ratio).
   * *Frequency-Domain HRV*: Computed by interpolating RR intervals at 4 Hz and applying Welch PSD to integrate power in the ULF, VLF, LF, and HF bands.
   * *ECG Complexity*: MSE of the RR intervals for scales 1–20 (integrated over 5 ranges).
3. **EOG Features (10 features - Novel Addition)**:
   * *Variance & MAE*: Variance and Mean Absolute Error of LOC and ROC signals (capturing eye movement amplitude).
   * *Slow/Fast Spectral Power*: PSD integral in 0.5–2 Hz (slow rolling eye movements of N1) and 2–10 Hz (rapid eye movements of REM) bands.
   * *Out-of-Phase Correlation*: The Pearson correlation coefficient ($r$) between LOC and ROC. During out-of-phase movements characteristic of REM sleep, $r$ becomes strongly negative.
   * *EOG Complexity*: Sample entropy of the EOG signal.

### 2.3 Feature Selection and Compression
To avoid the curse of dimensionality, features are scaled via z-score normalization and selected using the **Minimum Redundancy Maximum Relevance (mRMR)** algorithm to choose the top 25 features. These are compressed using **Principal Component Analysis (PCA)**, retaining 99% of the explained variance (yielding 22 principal components).

---

## 3. Results & Discussion

### 3.1 Classification Performance
We evaluate the framework using two standard schemes: Stratified 10-Fold Cross-Validation (shuffled) and Subject-Wise Leave-One-Subject-Out (LOSO) Cross-Validation.

#### Table 1: Stratified 10-Fold CV Performance (Subject-Dependent)
| Classifier | Accuracy (%) | F1-Macro (%) | Cohen's Kappa |
| :--- | :---: | :---: | :---: |
| **SVM** | **80.87%** | **76.59%** | **0.7518** |
| **Random Forest** | 79.96% | 75.50% | 0.7386 |
| **k-NN** | 78.49% | 74.67% | 0.7207 |
| **LDA** | 69.55% | 64.96% | 0.6007 |

#### Table 2: Subject-Wise Cross-Validation Performance (Subject-Independent)
| Classifier | Accuracy (%) | F1-Macro (%) | Cohen's Kappa |
| :--- | :---: | :---: | :---: |
| **SVM** | **73.93%** | **69.60%** | **0.6630** |
| **Random Forest** | 71.22% | 65.08% | 0.6239 |
| **k-NN** | 65.79% | 61.26% | 0.5580 |
| **LDA** | 63.53% | 58.71% | 0.5243 |

### 3.2 Discussion of EOG and ECG Contributions
The mRMR algorithm ranked the out-of-phase EOG correlation coefficient (`eog_corr`) as the **second most important feature** in the entire 50-feature pool, outperforming almost all EEG frequency features. This mathematically validates the physiological hypothesis that EOG signals are crucial for REM stage disambiguation. By adding EOG, the classification of REM sleep achieved an F1-score of **67%** in the subject-independent task, representing a substantial improvement over standard EEG-only setups.

---

## 4. Conclusion
This study successfully implemented and evaluated an interpretable, lightweight, tri-modal sleep staging framework using EEG, ECG, and EOG features. By combining EMD envelope power, multiscale entropy, HRV spectral features, and EOG out-of-phase correlation, we achieved an SVM accuracy of **80.87%** (matching SOTA within 3.5%). The low computational complexity of this pipeline and its reliance on explainable, medically validated features make it highly suitable for translation into portable, edge-computing home sleep diagnostic hardware.
