import os
import sys
import subprocess

def main():
    print("="*60)
    print("   MULTIMODAL SLEEP STAGING PROJECT: RUNNER")
    print("="*60)
    
    # Paths
    raw_dir = r"C:\EEG\data\ISRUC_S3\RawData\ISRUC-Sleep-III"
    preprocessed_dir = r"C:\EEG\data\ISRUC_S3\preprocessed"
    features_dir = r"C:\EEG\data\ISRUC_S3\features"
    csv_path = r"C:\EEG\features_csv\combined_features.csv"
    
    # Check dataset
    if not os.path.exists(raw_dir) or len(os.listdir(raw_dir)) == 0:
        print("[!] Raw dataset not found. Running downloader...")
        subprocess.run(["python", "download_data_mega.py"], check=True)
    else:
        print("[+] Raw dataset (ISRUC-S3) found.")
        
    # Check preprocessing
    if not os.path.exists(preprocessed_dir) or len(os.listdir(preprocessed_dir)) == 0:
        print("[!] Preprocessed files not found. Running preprocessing...")
        subprocess.run(["python", "preprocess.py"], check=True)
    else:
        print("[+] Preprocessed signal epochs found.")
        
    # Check features
    if not os.path.exists(features_dir) or len(os.listdir(features_dir)) == 0:
        print("[!] Extracted features not found. Running feature extraction...")
        subprocess.run(["python", "features_extraction.py"], check=True)
    else:
        print("[+] Extracted features found.")
        
    # Check CSV export
    if not os.path.exists(csv_path):
        print("[!] CSV dataset not found. Generating CSV files...")
        subprocess.run(["python", "convert_features_to_csv.py"], check=True)
    else:
        print("[+] CSV feature datasets found.")
        
    # Run training
    print("\n" + "="*50)
    print("   RUNNING MACHINE LEARNING CLASSIFIERS")
    print("="*50)
    print("\nRunning Leave-One-Subject-Out Cross-Validation (train.py)...")
    subprocess.run(["python", "train.py"], check=True)
    
    print("\nRunning Stratified 10-Fold Cross-Validation (train_kfold.py)...")
    subprocess.run(["python", "train_kfold.py"], check=True)
    
    print("\n" + "="*60)
    print("   PROJECT RUN COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    main()
