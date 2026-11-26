import kagglehub
import shutil
import os

#project data directory
project_data_dir=os.path.join(os.path.dirname(__file__), "data")
os.makedirs(project_data_dir, exist_ok=True)

def download_dataset(dataset_id, folder_name):
    print(f"Downloading {dataset_id}...")

    #download to kagglehub cache
    cache=kagglehub.dataset_download(dataset_id)

    #create destination folder
    dest=os.path.join(project_data_dir, folder_name)
    os.makedirs(dest, exist_ok=True)

    #copy files
    for file in os.listdir(cache):
        src=os.path.join(cache, file)
        dst=os.path.join(dest, file)

        if os.path.isfile(src):
            shutil.copy2(src, dst)

    print(f"Files copied to: {dest}")


#spambase dataset
download_dataset(
    "denizdagli1/spambase",
    "spambase"
)

#breast cancer wisconsin dataset
download_dataset(
    "uciml/breast-cancer-wisconsin-data",
    "breast_cancer_wisconsin"
)