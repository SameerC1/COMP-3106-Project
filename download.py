import kagglehub
import shutil
import os

# Project data directory
project_data_dir = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(project_data_dir, exist_ok=True)

def download_dataset(dataset_id, folder_name):
    print(f"Downloading {dataset_id}...")

    # Download to KaggleHub cache
    download_path = kagglehub.dataset_download(dataset_id)

    # Create destination folder
    dest_dir = os.path.join(project_data_dir, folder_name)
    os.makedirs(dest_dir, exist_ok=True)

    # Copy files
    for file in os.listdir(download_path):
        src = os.path.join(download_path, file)
        dst = os.path.join(dest_dir, file)

        if os.path.isfile(src):
            shutil.copy2(src, dst)

    print(f"Files copied to: {dest_dir}")


# SpamBase dataset
download_dataset(
    "denizdagli1/spambase",
    "spambase"
)

# Breast Cancer Wisconsin dataset
download_dataset(
    "uciml/breast-cancer-wisconsin-data",
    "breast_cancer_wisconsin"
)