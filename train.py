import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, classification_report
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

# Set paths
csv_path = r"C:\EEG\features_csv\combined_features.csv"

def run_mrmr_fast(X, y, k=25):
    """
    Implements mRMR feature selection on scaled training data X.
    """
    n_features = X.shape[1]
    feature_names = list(X.columns)
    
    # Calculate relevance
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
        
    return [feature_names[idx] for idx in selected_indices]

def main():
    if not os.path.exists(csv_path):
        print(f"Dataset not found at: {csv_path}")
        return
        
    print("Loading combined dataset...")
    df = pd.read_csv(csv_path)
    
    # Identify subjects
    subjects = sorted(df['subject_id'].unique())
    print(f"Found subjects: {subjects}")
    
    # Features and labels
    exclude_cols = ['subject_id', 'epoch_index', 'sleep_stage']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Fill NaNs with column median
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    
    # Dictionary to hold predictions for each model
    models = {
        'SVM': SVC(C=1.0, kernel='rbf', random_state=42),
        'RF': RandomForestClassifier(n_estimators=100, random_state=42),
        'kNN': KNeighborsClassifier(n_neighbors=5),
        'LDA': LinearDiscriminantAnalysis()
    }
    
    predictions = {model_name: [] for model_name in models}
    y_true_all = []
    
    # Leave-One-Subject-Out Cross-Validation
    for test_subject in subjects:
        print(f"\n--- Cross-Validation Fold: Testing on Subject {test_subject} ---")
        
        # Split data
        train_df = df[df['subject_id'] != test_subject]
        test_df = df[df['subject_id'] == test_subject]
        
        X_train = train_df[feature_cols].copy()
        y_train = train_df['sleep_stage'].copy()
        X_test = test_df[feature_cols].copy()
        y_test = test_df['sleep_stage'].copy()
        
        # 1. Scale features
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
        X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols)
        
        # 2. Feature Selection (mRMR) on training data
        print("Selecting top 25 features via mRMR...")
        selected_feats = run_mrmr_fast(X_train_scaled, y_train, k=25)
        
        X_train_sel = X_train_scaled[selected_feats]
        X_test_sel = X_test_scaled[selected_feats]
        
        # 3. Dimensionality Reduction (PCA) on selected features
        print("Fitting PCA (99% variance)...")
        pca = PCA(n_components=0.99, svd_solver='full', random_state=42)
        X_train_pca = pca.fit_transform(X_train_sel)
        X_test_pca = pca.transform(X_test_sel)
        
        print(f"Compressed {len(selected_feats)} features to {X_train_pca.shape[1]} PCA components.")
        
        # 4. Train and predict
        for name, clf in models.items():
            clf.fit(X_train_pca, y_train)
            preds = clf.predict(X_test_pca)
            predictions[name].extend(preds)
            
        y_true_all.extend(y_test)
        
    y_true_all = np.array(y_true_all)
    
    # 5. Evaluate and report
    print("\n" + "="*50)
    print("FINAL EVALUATION RESULTS (Leave-One-Subject-Out)")
    print("="*50)
    
    sleep_stages = [0, 1, 2, 3, 5]
    stage_names = ['Wake', 'N1', 'N2', 'N3', 'REM']
    
    results_summary = []
    
    for name in models:
        y_pred = np.array(predictions[name])
        
        acc = accuracy_score(y_true_all, y_pred)
        f1_macro = f1_score(y_true_all, y_pred, average='macro')
        kappa = cohen_kappa_score(y_true_all, y_pred)
        
        # Per-class F1-scores
        rep = classification_report(y_true_all, y_pred, labels=sleep_stages, target_names=stage_names, output_dict=True)
        
        row = {
            'Classifier': name,
            'Accuracy': acc,
            'F1-Macro': f1_macro,
            'Kappa': kappa,
            'Wake-F1': rep['Wake']['f1-score'],
            'N1-F1': rep['N1']['f1-score'],
            'N2-F1': rep['N2']['f1-score'],
            'N3-F1': rep['N3']['f1-score'],
            'REM-F1': rep['REM']['f1-score']
        }
        results_summary.append(row)
        
        print(f"\nClassifier: {name}")
        print(f"Accuracy: {acc:.4f} | F1-Macro: {f1_macro:.4f} | Kappa: {kappa:.4f}")
        print("Classification Report:")
        print(classification_report(y_true_all, y_pred, labels=sleep_stages, target_names=stage_names))
        
    # Save results summary to pickle and CSV
    results_df = pd.DataFrame(results_summary)
    results_df.to_csv(r"C:\EEG\features_csv\evaluation_results.csv", index=False)
    print(f"\nSaved final results to C:\\EEG\\features_csv\\evaluation_results.csv")
    
if __name__ == "__main__":
    main()
