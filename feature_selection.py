import os
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Set paths
csv_path = r"C:\EEG\features_csv\combined_features.csv"
output_dir = r"C:\EEG\data\ISRUC_S3\selection"
os.makedirs(output_dir, exist_ok=True)

def run_mrmr(X, y, k=25):
    """
    Implements mRMR (minimum Redundancy Maximum Relevance) using Scikit-Learn's Mutual Information.
    """
    n_features = X.shape[1]
    feature_names = list(X.columns)
    
    print("\n--- Running mRMR Feature Selection ---")
    print(f"Calculating relevance (mutual information with sleep stages) for all {n_features} features...")
    relevance = mutual_info_classif(X, y, random_state=42)
    
    selected_indices = []
    # Select first feature with highest relevance
    first_idx = np.argmax(relevance)
    selected_indices.append(first_idx)
    print(f"1. Selected: '{feature_names[first_idx]}' (Relevance: {relevance[first_idx]:.4f})")
    
    mi_matrix = {}  # Cache for mutual information between feature pairs
    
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
                    # Estimate mutual information between continuous features i and sel_idx
                    mi_val = mutual_info_regression(X.iloc[:, [sel_idx]], X.iloc[:, i], random_state=42)[0]
                    mi_matrix[pair] = mi_val
                redundancy_sum += mi_matrix[pair]
                
            redundancy = redundancy_sum / len(selected_indices)
            score = relevance[i] - redundancy
            
            if score > best_score:
                best_score = score
                best_idx = i
                
        selected_indices.append(best_idx)
        print(f"{step+1}. Selected: '{feature_names[best_idx]}' (Relevance: {relevance[best_idx]:.4f}, Score: {best_score:.4f})")
        
    selected_features = [feature_names[idx] for idx in selected_indices]
    return selected_features

def main():
    if not os.path.exists(csv_path):
        print(f"Combined features CSV not found at: {csv_path}")
        return
        
    print("Loading combined features dataset...")
    df = pd.read_csv(csv_path)
    
    # Exclude metadata columns
    exclude_cols = ['subject_id', 'epoch_index', 'sleep_stage']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].copy()
    y = df['sleep_stage'].copy()
    
    # Fill any NaNs with column median
    X = X.fillna(X.median())
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    # Run mRMR
    top_features = run_mrmr(X_scaled, y, k=25)
    
    # Run PCA on the selected 25 features
    print("\n--- Running PCA on Top 25 Features ---")
    X_selected = X_scaled[top_features]
    
    # Fit PCA keeping 99% variance
    pca = PCA(n_components=0.99, svd_solver='full', random_state=42)
    X_pca = pca.fit_transform(X_selected)
    
    print(f"Original feature count: {len(feature_cols)}")
    print(f"After mRMR selection: {len(top_features)}")
    print(f"After PCA (explaining 99% variance): {X_pca.shape[1]} components")
    print(f"Explained variance ratio by component: {pca.explained_variance_ratio_}")
    
    # Save the selected features list
    save_path = os.path.join(output_dir, "selected_features_list.txt")
    with open(save_path, "w") as f:
        for feat in top_features:
            f.write(f"{feat}\n")
            
    print(f"\nSaved list of selected features to: {save_path}")

if __name__ == "__main__":
    main()
