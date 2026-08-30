import os
import urllib.request
import patoolib

# Create target directories
base_dir = r"C:\EEG\data\ISRUC_S3"
raw_dir = os.path.join(base_dir, "RawData")
os.makedirs(raw_dir, exist_ok=True)

print("Starting download of ISRUC-S3 dataset (10 subjects)...")

for i in range(1, 11):
    rar_name = f"{i}.rar"
    url = f"http://dataset.isr.uc.pt/ISRUC_Sleep/subgroupIII/{rar_name}"
    local_path = os.path.join(raw_dir, rar_name)
    
    # Download file
    if not os.path.exists(local_path):
        print(f"Downloading Subject {i} from {url}...")
        try:
            urllib.request.urlretrieve(url, local_path)
            print(f"Successfully downloaded Subject {i}.")
        except Exception as e:
            print(f"Error downloading Subject {i}: {e}")
    else:
        print(f"Subject {i} already downloaded.")
        
    # Extract file
    extract_path = os.path.join(raw_dir, f"subject_{i}")
    if not os.path.exists(extract_path):
        os.makedirs(extract_path, exist_ok=True)
        print(f"Extracting Subject {i} to {extract_path}...")
        try:
            patoolib.extract_archive(local_path, outdir=extract_path)
            print(f"Successfully extracted Subject {i}.")
        except Exception as e:
            print(f"Error extracting Subject {i}: {e}")
    else:
        print(f"Subject {i} already extracted.")

print("All downloads and extractions completed!")
