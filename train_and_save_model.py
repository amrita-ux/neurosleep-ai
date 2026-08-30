import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

# Set paths
csv_path = r"C:\EEG\features_csv\combined_features.csv"
model_dir = r"C:\EEG\models"
os.makedirs(model_dir, exist_ok=True)

def run_mrmr_fast(X, y, k=25):
    n_features = X.shape[1]
    feature_names = list(X.columns)
    
    print("Calculating relevance (mutual information)...")
    relevance = mutual_info_classif(X, y, random_state=42)
    
    selected_indices = []
    first_idx = np.argmax(relevance)
    selected_indices.append(first_idx)
    
    mi_matrix = {}
    for step in range(1, k):
        best_score = -float('inf')
        best_idx = -1
        
        for i in range(n_features):
            if i in selected_indices:
                continue
                
            redundancy_sum = 0.0
            for sel_idx in selected_indices:
                pair = tuple(sorted((i, sel_idx)))
                if pair not in mi_matrix:
                    mi_val = mutual_info_regression(X.iloc[:, [sel_idx]], X.iloc[:, i], random_state=42)[0]
                    mi_matrix[pair] = mi_val
                redundancy_sum += mi_matrix[pair]
                
            redundancy = redundancy_sum / len(selected_indices)
            score = relevance[i] - redundancy
            
            if score > best_score:
                best_score = score
                best_idx = i
                
        selected_indices.append(best_idx)
        print(f"Feature {step+1}/{k} selected: {feature_names[best_idx]}")
        
    return [feature_names[idx] for idx in selected_indices]

def main():
    print("Loading features...")
    df = pd.read_csv(csv_path)
    
    exclude_cols = ['subject_id', 'epoch_index', 'sleep_stage']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Clean NaNs
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    
    X = df[feature_cols].copy()
    y = df['sleep_stage'].copy()
    
    print("Fitting Scaler...")
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)
    
    print("Running feature selection (mRMR)...")
    selected_features = run_mrmr_fast(X_scaled, y, k=25)
    
    X_sel = X_scaled[selected_features]
    
    print("Fitting PCA...")
    pca = PCA(n_components=0.99, svd_solver='full', random_state=42)
    X_pca = pca.fit_transform(X_sel)
    
    print(f"Features compressed to {X_pca.shape[1]} components.")
    
    print("Training SVM Model...")
    svm = SVC(C=1.0, kernel='rbf', probability=True, random_state=42)
    svm.fit(X_pca, y)
    
    # Save objects
    print("Saving objects to disk...")
    with open(os.path.join(model_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(model_dir, "pca.pkl"), "wb") as f:
        pickle.dump(pca, f)
    with open(os.path.join(model_dir, "svm.pkl"), "wb") as f:
        pickle.dump(svm, f)
    with open(os.path.join(model_dir, "selected_features.pkl"), "wb") as f:
        pickle.dump(selected_features, f)
        
    print("All models trained and saved successfully in C:\\EEG\\models\\")

if __name__ == "__main__":
    main()
