import os
import pickle
import numpy as np
import scipy.signal
import scipy.interpolate
from PyEMD import EMD
import neurokit2 as nk
from multiprocessing import Pool

# Set paths
input_dir = r"C:\EEG\data\ISRUC_S3\preprocessed"
output_dir = r"C:\EEG\data\ISRUC_S3\features"
os.makedirs(output_dir, exist_ok=True)

EEG_CHANNELS_COUNT = 6
SFREQ = 200.0

# ----------------- Helper Functions -----------------

def compute_sampen_fast(signal, m=2, r=None):
    """
    Compute Sample Entropy of a 1D signal using NeuroKit2
    """
    if len(signal) < m + 1:
        return 0.0
    if r is None:
        r = 0.15 * np.std(signal)
    if r == 0:
        return 0.0
    try:
        se, _ = nk.entropy_sample(signal, delay=1, dimension=m, tolerance=r)
        return se if (not np.isnan(se) and not np.isinf(se)) else 0.0
    except:
        return 0.0

def coarse_grain(signal, scale):
    """
    Coarse-grain the signal by averaging data points within non-overlapping windows.
    """
    if scale == 1:
        return signal
    n = len(signal)
    n_new = n // scale
    if n_new == 0:
        return np.array([])
    reshaped = signal[:n_new * scale].reshape((n_new, scale))
    return np.mean(reshaped, axis=1)

def extract_eeg_features_for_channel(channel_signal):
    """
    Extract 4 features for a single EEG channel:
    1. MSE_delta
    2. MSE_alpha
    3. IMF_delta_power
    4. IMF_alpha_power
    """
    # Standard deviation for tolerance
    std_val = np.std(channel_signal)
    r = 0.15 * std_val if std_val > 0 else 1.0
    
    # 1. Multiscale Entropy (MSE)
    # Alpha scales: 8 to 12
    alpha_scales = np.arange(8, 13)
    alpha_ents = [compute_sampen_fast(coarse_grain(channel_signal, s), m=2, r=r) for s in alpha_scales]
    mse_alpha = np.trapz(alpha_ents, alpha_scales)
    
    # Delta scales: 25 to 200 (using a grid of 15 scales to speed up)
    delta_scales = np.unique(np.round(np.linspace(25, 200, 15)).astype(int))
    delta_ents = [compute_sampen_fast(coarse_grain(channel_signal, s), m=2, r=r) for s in delta_scales]
    mse_delta = np.trapz(delta_ents, delta_scales)
    
    # 2. Empirical Mode Decomposition (EMD)
    imf_delta_power = 0.0
    imf_alpha_power = 0.0
    
    try:
        emd = EMD()
        imfs = emd(channel_signal)
        
        for imf in imfs:
            # Compute PSD of IMF to find its peaking frequency
            if len(imf) > 256:
                freqs, psd = scipy.signal.welch(imf, fs=SFREQ, nperseg=256)
            else:
                freqs, psd = scipy.signal.welch(imf, fs=SFREQ, nperseg=len(imf))
                
            peak_freq = freqs[np.argmax(psd)]
            
            # Envelope of IMF using Hilbert transform
            analytic_signal = scipy.signal.hilbert(imf)
            amplitude_envelope = np.abs(analytic_signal)
            
            # Average envelope power (mean squared envelope)
            envelope_power = np.mean(amplitude_envelope ** 2)
            
            # Group by peaking frequency
            if 0.5 <= peak_freq <= 4.0:
                imf_delta_power += envelope_power
            elif 8.0 <= peak_freq <= 13.0:
                imf_alpha_power += envelope_power
    except Exception as e:
        # If EMD fails for any reason, power remains 0.0
        pass
        
    return [mse_delta, mse_alpha, imf_delta_power, imf_alpha_power]

def extract_ecg_features(rr_intervals):
    """
    Extract 16 ECG features from 5-minute RR interval sequence:
    - 5 MSE features
    - 6 Time-domain HRV features
    - 5 Frequency-domain HRV features
    """
    if len(rr_intervals) < 10:
        return [0.0] * 16
        
    std_val = np.std(rr_intervals)
    r = 0.25 * std_val if std_val > 0 else 1.0
    
    # 1. MSE of RR intervals (scales 1 to 20)
    rr_scales = np.arange(1, 21)
    rr_ents = [compute_sampen_fast(coarse_grain(rr_intervals, s), m=2, r=r) for s in rr_scales]
    
    # Calculate areas under different scale ranges
    mse_1_5 = np.sum(rr_ents[0:5])
    mse_6_10 = np.sum(rr_ents[5:10])
    mse_11_15 = np.sum(rr_ents[10:15])
    mse_16_20 = np.sum(rr_ents[15:20])
    mse_1_20 = np.sum(rr_ents)
    
    # 2. Time-Domain HRV Measures
    mRR = np.mean(rr_intervals)
    HR = 60.0 / mRR if mRR > 0 else 0.0
    SDNN = std_val
    
    diff_rr = np.diff(rr_intervals)
    RMSSD = np.sqrt(np.mean(diff_rr ** 2)) if len(diff_rr) > 0 else 0.0
    
    # Poincaré Plot Features
    # SD1 = sqrt(0.5 * Var(diff_rr))
    # SD2 = sqrt(2 * Var(rr) - 0.5 * Var(diff_rr))
    var_diff = np.var(diff_rr) if len(diff_rr) > 0 else 0.0
    SD1 = np.sqrt(0.5 * var_diff)
    SD2 = np.sqrt(max(0.0, 2.0 * (std_val**2) - 0.5 * var_diff))
    SD_Ratio = SD1 / SD2 if SD2 > 0 else 0.0
    
    # 3. Frequency-Domain HRV Measures
    # Interpolate RR intervals at 4 Hz with cubic spline
    time_points = np.cumsum(rr_intervals)
    time_points = time_points - time_points[0]  # start at 0
    
    ulf, vlf, lf, hf, lf_hf_ratio = 0.0, 0.0, 0.0, 0.0, 0.0
    
    if time_points[-1] > 10:  # need at least 10 seconds of data
        try:
            # 4 Hz grid
            fs_interp = 4.0
            t_interp = np.arange(0, time_points[-1], 1.0 / fs_interp)
            
            cs = scipy.interpolate.CubicSpline(time_points, rr_intervals)
            rr_interp = cs(t_interp)
            
            # Welch PSD
            nperseg = min(len(rr_interp), 256)
            freqs, psd = scipy.signal.welch(rr_interp, fs=fs_interp, nperseg=nperseg)
            
            # Integrate PSD in bands
            # ULF: 0 to 0.003 Hz
            # VLF: 0.003 to 0.04 Hz
            # LF: 0.04 to 0.15 Hz
            # HF: 0.15 to 0.4 Hz
            ulf = np.trapz(psd[(freqs >= 0) & (freqs < 0.003)], freqs[(freqs >= 0) & (freqs < 0.003)])
            vlf = np.trapz(psd[(freqs >= 0.003) & (freqs < 0.04)], freqs[(freqs >= 0.003) & (freqs < 0.04)])
            lf = np.trapz(psd[(freqs >= 0.04) & (freqs < 0.15)], freqs[(freqs >= 0.04) & (freqs < 0.15)])
            hf = np.trapz(psd[(freqs >= 0.15) & (freqs < 0.40)], freqs[(freqs >= 0.15) & (freqs < 0.40)])
            
            # Convert to float and fill NaNs
            ulf = float(np.nan_to_num(ulf))
            vlf = float(np.nan_to_num(vlf))
            lf = float(np.nan_to_num(lf))
            hf = float(np.nan_to_num(hf))
            
            lf_hf_ratio = lf / hf if hf > 0 else 0.0
        except Exception as e:
            pass
            
    return [
        mse_1_5, mse_6_10, mse_11_15, mse_16_20, mse_1_20,
        HR, SD1, SDNN, SD_Ratio, mRR, RMSSD,
        ulf, vlf, lf, hf, lf_hf_ratio
    ]

def extract_eog_features(eog_epoch):
    """
    Extract 10 EOG features from LOC-A2 and ROC-A1 channels (shape: 2 x 6000)
    """
    loc_signal = eog_epoch[0]
    roc_signal = eog_epoch[1]
    
    # 1. Variance
    loc_var = np.var(loc_signal)
    roc_var = np.var(roc_signal)
    
    # 2. Out-of-phase correlation coefficient (negative for rapid eye movements in REM)
    try:
        corr_matrix = np.corrcoef(loc_signal, roc_signal)
        corr_coef = corr_matrix[0, 1] if not np.isnan(corr_matrix[0, 1]) else 0.0
    except:
        corr_coef = 0.0
        
    # 3. Mean absolute amplitude (MAE)
    loc_mae = np.mean(np.abs(loc_signal))
    roc_mae = np.mean(np.abs(roc_signal))
    
    # 4. Power Spectral Density bands
    # Slow eye movements (0.5 - 2.0 Hz) and rapid eye movements (2.0 - 10.0 Hz)
    loc_slow, loc_fast = 0.0, 0.0
    roc_slow, roc_fast = 0.0, 0.0
    
    try:
        f_loc, psd_loc = scipy.signal.welch(loc_signal, fs=SFREQ, nperseg=256)
        loc_slow = np.trapz(psd_loc[(f_loc >= 0.5) & (f_loc < 2.0)], f_loc[(f_loc >= 0.5) & (f_loc < 2.0)])
        loc_fast = np.trapz(psd_loc[(f_loc >= 2.0) & (f_loc < 10.0)], f_loc[(f_loc >= 2.0) & (f_loc < 10.0)])
        
        f_roc, psd_roc = scipy.signal.welch(roc_signal, fs=SFREQ, nperseg=256)
        roc_slow = np.trapz(psd_roc[(f_roc >= 0.5) & (f_roc < 2.0)], f_roc[(f_roc >= 0.5) & (f_roc < 2.0)])
        roc_fast = np.trapz(psd_roc[(f_roc >= 2.0) & (f_roc < 10.0)], f_roc[(f_roc >= 2.0) & (f_roc < 10.0)])
    except:
        pass
        
    # 5. Complexity (Sample Entropy at scale 1)
    loc_sampen = compute_sampen_fast(loc_signal, m=2)
    
    return [
        float(np.nan_to_num(loc_var)), float(np.nan_to_num(roc_var)), float(np.nan_to_num(corr_coef)),
        float(np.nan_to_num(loc_mae)), float(np.nan_to_num(roc_mae)),
        float(np.nan_to_num(loc_slow)), float(np.nan_to_num(loc_fast)),
        float(np.nan_to_num(roc_slow)), float(np.nan_to_num(roc_fast)),
        float(np.nan_to_num(loc_sampen))
    ]

# ----------------- Processing Pipeline -----------------

def process_subject(subj_id):
    pkl_path = os.path.join(input_dir, f"subject_{subj_id}.pkl")
    out_path = os.path.join(output_dir, f"features_subject_{subj_id}.pkl")
    
    if not os.path.exists(pkl_path):
        print(f"Skipping Subject {subj_id} (missing preprocessed file)")
        return
        
    print(f"Starting feature extraction for Subject {subj_id}...")
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
        
    eeg_epochs = data['eeg']      # shape: (num_epochs, 6, 6000)
    eog_epochs = data['eog']      # shape: (num_epochs, 2, 6000)
    rr_windows = data['rr_5min']   # list of length num_epochs
    labels = data['labels']        # shape: (num_epochs,)
    
    num_epochs = len(labels)
    all_features = []
    
    for epoch_idx in range(num_epochs):
        # 1. EEG Features (24 features)
        eeg_feat = []
        for ch_idx in range(EEG_CHANNELS_COUNT):
            ch_sig = eeg_epochs[epoch_idx, ch_idx, :]
            ch_feat = extract_eeg_features_for_channel(ch_sig)
            eeg_feat.extend(ch_feat)
            
        # 2. ECG Features (16 features)
        rr_sig = rr_windows[epoch_idx]
        ecg_feat = extract_ecg_features(rr_sig)
        
        # 3. EOG Features (10 features)
        eog_sig = eog_epochs[epoch_idx]
        eog_feat = extract_eog_features(eog_sig)
        
        # Combine (50 features total)
        combined_feat = np.array(eeg_feat + ecg_feat + eog_feat)
        all_features.append(combined_feat)
        
        if (epoch_idx + 1) % 100 == 0 or (epoch_idx + 1) == num_epochs:
            print(f"Subject {subj_id}: Extracted features for {epoch_idx + 1}/{num_epochs} epochs.")
            
    # Save subject features
    res_data = {
        'features': np.array(all_features),
        'labels': labels,
        'epoch_indices': data['epoch_indices']
    }
    
    with open(out_path, 'wb') as f:
        pickle.dump(res_data, f)
        
    print(f"Finished Subject {subj_id}. Saved features to {out_path}!")

def main():
    print("Initializing feature extraction pipeline...")
    # Using a process pool to process subjects in parallel (up to 4 subjects at once)
    # This prevents overloading CPU memory but speeds up process significantly.
    num_workers = min(os.cpu_count() or 1, 4)
    print(f"Using {num_workers} parallel workers.")
    
    with Pool(processes=num_workers) as pool:
        pool.map(process_subject, range(1, 11))
        
    print("\nFeature extraction completed successfully for all subjects!")

if __name__ == "__main__":
    main()
