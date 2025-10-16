import pandas as pd
import shutil
import os

SOURCE_ROOT_DIR = "E:/bioscan/images/original_full"
TARGET_DIR = "D:/dlearning-experiment/target-species"
METADATA_DIR = "./tools/new-filtered-metadata.csv"

# Read the target metadata
df = pd.read_csv(METADATA_DIR)

os.makedirs(TARGET_DIR, exist_ok=True)

for row_index, row in df.iterrows():
    image_name = row['image_file']
    chunk_number = row['chunk_number']
    species = row['species']

    source_path = os.path.normpath(os.path.join(SOURCE_ROOT_DIR, f"part{chunk_number}", image_name))

    if not os.path.exists(source_path):
        print(f"Source file does not exist: {source_path}")
        continue

    target_dir = os.path.normpath(os.path.join(TARGET_DIR, species))
    target_path = os.path.normpath(os.path.join(target_dir, image_name))
    os.makedirs(target_dir, exist_ok=True)

    print(f"Copying {source_path} to {target_path}")

    try:
        shutil.copy(source_path, target_path)
    except OSError as e:
        print(f"Error copying file {source_path} to {target_path}: {e}")
        print(f"Source path: {source_path}")
        print(f"Target path: {target_path}")
