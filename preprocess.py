import os
import mne
import numpy as np
import pandas as pd
import neurokit2 as nk
import pickle
from scipy.signal import medfilt

# Set paths
base_dir = r"C:\EEG\data\ISRUC_S3\RawData\ISRUC-Sleep-III"
output_dir = r"C:\EEG\data\ISRUC_S3\preprocessed"
os.makedirs(output_dir, exist_ok=True)

EEG_CHANNELS = ['F3-A2', 'C3-A2', 'O1-A2', 'F4-A1', 'C4-A1', 'O2-A1']
ECG_CHANNEL = 'X2'
SFREQ = 200.0  # sampling rate is 200 Hz
EPOCH_SEC = 30
EPOCH_SAMPLES = int(SFREQ * EPOCH_SEC)  # 6000 samples

def clean_rr_intervals(rr_intervals):
    """
    Remove outliers using a 21-point moving window.
    If an RR interval is outside [0.5 * mRR, 1.5 * mRR], replace it with mRR.
    """
    if len(rr_intervals) < 21:
        return rr_intervals
    
    cleaned = np.copy(rr_intervals)
    half_w = 10
    for idx in range(len(rr_intervals)):
        # Define window boundaries
        start = max(0, idx - half_w)
        end = min(len(rr_intervals), idx + half_w + 1)
        window = rr_intervals[start:end]
        mRR = np.median(window)
        
        val = rr_intervals[idx]
        if val < 0.5 * mRR or val > 1.5 * mRR:
            cleaned[idx] = mRR
    return cleaned

def preprocess_subject(subj_id):
    subj_folder = os.path.join(base_dir, str(subj_id))
    edf_path = os.path.join(subj_folder, f"{subj_id}.edf")
    exp1_txt = os.path.join(subj_folder, f"{subj_id}_1.txt")
    exp2_txt = os.path.join(subj_folder, f"{subj_id}_2.txt")
    
    if not (os.path.exists(edf_path) and os.path.exists(exp1_txt) and os.path.exists(exp2_txt)):
        print(f"Skipping Subject {subj_id} (missing files)")
        return
        
    print(f"\n--- Preprocessing Subject {subj_id} ---")
    
    # 1. Load labels and align experts
    labels1 = np.loadtxt(exp1_txt, dtype=int)
    labels2 = np.loadtxt(exp2_txt, dtype=int)
    
    num_epochs = min(len(labels1), len(labels2))
    labels1 = labels1[:num_epochs]
    labels2 = labels2[:num_epochs]
    
    # Filter where experts agree
    agree_mask = (labels1 == labels2)
    valid_indices = np.where(agree_mask)[0]
    aligned_labels = labels1[agree_mask]
    
    print(f"Total Epochs: {num_epochs}, Valid (Agreed) Epochs: {len(valid_indices)}")
    
    # 2. Read raw signals
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    
    # Bandpass filter EEG (0.5 - 40 Hz)
    print("Filtering EEG channels...")
    raw_eeg = raw.copy().pick(EEG_CHANNELS)
    raw_eeg.filter(0.5, 40.0, fir_design='firwin', verbose=False)
    eeg_data_all = raw_eeg.get_data()
    
    # Bandpass filter EOG (0.5 - 15 Hz)
    print("Filtering EOG channels...")
    EOG_CHANNELS = ['LOC-A2', 'ROC-A1']
    raw_eog = raw.copy().pick(EOG_CHANNELS)
    raw_eog.filter(0.5, 15.0, fir_design='firwin', verbose=False)
    eog_data_all = raw_eog.get_data()
    
    # Extract ECG channel
    print("Processing ECG signal...")
    ecg_signal = raw.get_data(picks=ECG_CHANNEL)[0]
    
    # Detect R-peaks in ECG
    # Using neurokit2 clean and peak detection
    try:
        ecg_cleaned = nk.ecg_clean(ecg_signal, sampling_rate=SFREQ)
        peaks_dict = nk.ecg_peaks(ecg_cleaned, sampling_rate=SFREQ)
        r_peaks = peaks_dict[1]['ECG_R_Peaks']  # sample indices of R peaks
    except Exception as e:
        print(f"Error in ECG peak detection: {e}. Falling back to simple peak detection.")
        # Fallback simple threshold peak detector if neurokit fails
        r_peaks, _ = nk.ecg_peaks(ecg_signal, sampling_rate=SFREQ, method="prominent")
    
    # Convert R-peaks to time in seconds
    r_peaks_sec = r_peaks / SFREQ
    
    # Preprocess all valid epochs
    valid_eeg_epochs = []
    valid_eog_epochs = []
    valid_ecg_rr_5min = []
    
    for epoch_idx in valid_indices:
        # Segment EEG
        start_sample = epoch_idx * EPOCH_SAMPLES
        end_sample = start_sample + EPOCH_SAMPLES
        epoch_eeg = eeg_data_all[:, start_sample:end_sample]
        valid_eeg_epochs.append(epoch_eeg)
        
        # Segment EOG
        epoch_eog = eog_data_all[:, start_sample:end_sample]
        valid_eog_epochs.append(epoch_eog)
        
        # Segment ECG: 5-minute window centered around epoch
        epoch_center_sec = (epoch_idx * EPOCH_SEC) + (EPOCH_SEC / 2)
        window_start_sec = epoch_center_sec - 150  # -2.5 minutes
        window_end_sec = epoch_center_sec + 150    # +2.5 minutes
        
        # Filter R-peaks within this 5-minute window
        peaks_in_window = r_peaks_sec[(r_peaks_sec >= window_start_sec) & (r_peaks_sec <= window_end_sec)]
        
        if len(peaks_in_window) > 2:
            # Calculate RR intervals in seconds
            rr_intervals = np.diff(peaks_in_window)
            # Clean RR intervals
            rr_cleaned = clean_rr_intervals(rr_intervals)
        else:
            rr_cleaned = np.array([])
            
        valid_ecg_rr_5min.append(rr_cleaned)
        
    # Save output for subject
    subject_data = {
        'eeg': np.array(valid_eeg_epochs),
        'eog': np.array(valid_eog_epochs),
        'rr_5min': valid_ecg_rr_5min,
        'labels': aligned_labels,
        'epoch_indices': valid_indices
    }
    
    output_path = os.path.join(output_dir, f"subject_{subj_id}.pkl")
    with open(output_path, 'wb') as f:
        pickle.dump(subject_data, f)
        
    print(f"Subject {subj_id} preprocessed and saved to {output_path}!")

def main():
    for i in range(1, 11):
        preprocess_subject(i)
    print("\nAll subjects preprocessed successfully!")

if __name__ == "__main__":
    main()
