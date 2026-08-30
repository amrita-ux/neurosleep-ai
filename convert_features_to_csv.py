import os
import pickle
import pandas as pd
import numpy as np

# Set paths
pkl_dir = r"C:\EEG\data\ISRUC_S3\features"
csv_dir = r"C:\EEG\data\ISRUC_S3\features_csv"
os.makedirs(csv_dir, exist_ok=True)

EEG_CHANNELS = ['F3-A2', 'C3-A2', 'O1-A2', 'F4-A1', 'C4-A1', 'O2-A1']

# Generate column names
columns = []
# 24 EEG features (4 features per channel * 6 channels)
for ch in EEG_CHANNELS:
    columns.extend([
        f"eeg_{ch}_mse_delta",
        f"eeg_{ch}_mse_alpha",
        f"eeg_{ch}_imf_delta_power",
        f"eeg_{ch}_imf_alpha_power"
    ])

# 16 ECG features
columns.extend([
    "ecg_mse_1_5", "ecg_mse_6_10", "ecg_mse_11_15", "ecg_mse_16_20", "ecg_mse_1_20",
    "ecg_hr", "ecg_sd1", "ecg_sdnn", "ecg_sd_ratio", "ecg_mrr", "ecg_rmssd",
    "ecg_ulf", "ecg_vlf", "ecg_lf", "ecg_hf", "ecg_lf_hf_ratio"
])

# 10 EOG features
columns.extend([
    "eog_loc_var", "eog_roc_var", "eog_corr",
    "eog_loc_mean_abs", "eog_roc_mean_abs",
    "eog_loc_slow_power", "eog_loc_fast_power",
    "eog_roc_slow_power", "eog_roc_fast_power",
    "eog_loc_sampen"
])

def convert_to_csv(subj_id):
    pkl_path = os.path.join(pkl_dir, f"features_subject_{subj_id}.pkl")
    csv_path = os.path.join(csv_dir, f"features_subject_{subj_id}.csv")
    
    if not os.path.exists(pkl_path):
        print(f"Subject {subj_id} features not found, skipping.")
        return
        
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
        
    features = data['features']
    labels = data['labels']
    epoch_indices = data['epoch_indices']
    
    # Create DataFrame
    df = pd.DataFrame(features, columns=columns)
    df.insert(0, 'epoch_index', epoch_indices)
    df['sleep_stage'] = labels
    
    df.to_csv(csv_path, index=False)
    print(f"Saved Subject {subj_id} features to CSV at: {csv_path}")

def main():
    print("Converting all subject feature pickle files to CSV...")
    for i in range(1, 11):
        convert_to_csv(i)
        
    # Also save a combined CSV containing all subjects
    combined_dfs = []
    for i in range(1, 11):
        csv_path = os.path.join(csv_dir, f"features_subject_{i}.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df.insert(0, 'subject_id', i)
            combined_dfs.append(df)
            
    if combined_dfs:
        combined_df = pd.concat(combined_dfs, ignore_index=True)
        combined_csv_path = os.path.join(csv_dir, "combined_features.csv")
        combined_df.to_csv(combined_csv_path, index=False)
        print(f"\nSaved combined features CSV (all 10 subjects) to: {combined_csv_path}")

if __name__ == "__main__":
    main()
