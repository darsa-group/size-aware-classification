import os
import shutil
import random
import pandas as pd
import numpy as np

SRC_train_DIR = "D:/dlearning-experiment/dataset/train"
SRC_val_DIR = "D:/dlearning-experiment/dataset/val"
TAR_DIR = "D:/dlearning-experiment/imbalanced/subsets"
NUM_IMAGES_CSV = "D:/dlearning-experiment/imbalanced/class-distribution.csv"
df = pd.read_csv(NUM_IMAGES_CSV)

# ---------------------------------
# FOR BALANCED PROBLEM (UNCOMMENT FOR BALANCED EXPERIMENT)
# N = ['005', '006', '007', '008', '009', '010', '012', '015', '020', '025', '030', '035', '040', '045', '050']
# ---------------------------------


# ---------------------------------
# CALCULATE ENTROPY OF THE IMBALANCED SET (UNCOMMENT FOR IMBALANCED EXPERIMENT)
def calculate_entropy(row):
    p = row / np.sum(row)
    return -np.sum(p * np.log2(p))
# ---------------------------------


df['Entropy'] = df.apply(calculate_entropy, axis=1).round(3)


# ---------------------------------
# FOR BALANCED EXPERIMENT

# def copy_random_images(source_dir, dest_dir, num_images):
#     subdirectories = os.listdir(source_dir)
#
#     for subdir in subdirectories:
#         os.makedirs(os.path.join(dest_dir, subdir), exist_ok=True)
#         files = os.listdir(os.path.join(source_dir, subdir))
#         random.seed(42)  # Keep the randomness reproducible
#         num_images_int = int(num_images)
#         selected_files = random.sample(files, num_images_int)
#
#         for file in selected_files:
#             src_file = os.path.join(source_dir, subdir, file)
#             dest_file = os.path.join(dest_dir, subdir, file)
#             shutil.copy(src_file, dest_file)
#
#   # FOR BALANCED PROBLEM
# for num_images in N:
#     run_name = str(num_images)
#     experiment_path = os.path.join(TAR_DIR, run_name)
#
#     os.makedirs(experiment_path, exist_ok=True)
#
#     val_dest = os.path.join(experiment_path, "val")
#     copy_random_images(SRC_val_DIR, val_dest, num_images)
#
#     train_dest = os.path.join(experiment_path, "train")
#     copy_random_images(SRC_train_DIR, train_dest, num_images)

# ---------------------------------
# FOR IMBALANCED EXPERIMENT

for index, row in df.iterrows():
    experiment_number = index + 1
    experiment_path = os.path.join(TAR_DIR, f"experiment_{experiment_number}")
    os.makedirs(experiment_path, exist_ok=True)

    print(f"\n--- Experiment {experiment_number}: Copying images ---")
    N = [int(row[f'V{i+1}']) for i in range(65)]

    # Prepare train and val destination directories
    val_dest = os.path.join(experiment_path, "val")
    train_dest = os.path.join(experiment_path, "train")
    os.makedirs(val_dest, exist_ok=True)
    os.makedirs(train_dest, exist_ok=True)

    # Get the list of subdirectories (class names) and sort them
    subdirs = sorted(os.listdir(SRC_train_DIR))

    # Copy images for each class in the train and val directories
    for subdir, num_images in zip(subdirs, N):
        # Get paths for the current subdirectory
        train_subdir_path = os.path.join(SRC_train_DIR, subdir)
        val_subdir_path = os.path.join(SRC_val_DIR, subdir)

        # Check if both source directories exist
        if not os.path.exists(train_subdir_path) or not os.path.exists(val_subdir_path):
            print(f"Skipping {subdir} because source directories do not exist.")
            continue

        train_files = os.listdir(train_subdir_path)
        val_files = os.listdir(val_subdir_path)

        # Create subdirectory in the destination for this class
        train_class_dest = os.path.join(train_dest, subdir)
        val_class_dest = os.path.join(val_dest, subdir)
        os.makedirs(train_class_dest, exist_ok=True)
        os.makedirs(val_class_dest, exist_ok=True)

        # Ensure num_images is an integer
        num_images = int(num_images)

        # Check if there are enough files to copy
        if num_images <= len(train_files):
            # Randomly select files to copy
            selected_train_files = random.sample(train_files, num_images)
            for file in selected_train_files:
                src_file = os.path.join(train_subdir_path, file)
                dest_file = os.path.join(train_class_dest, file)
                shutil.copy(src_file, dest_file)
            print(f"Copied {num_images} train images for class '{subdir}'.")
        else:
            print(f"Error: Not enough train files for '{subdir}'. Requested: {num_images}, Available: {len(train_files)}")
            continue  # Skip to the next class

        if num_images <= len(val_files):
            # Randomly select files to copy
            selected_val_files = random.sample(val_files, num_images)
            for file in selected_val_files:
                src_file = os.path.join(val_subdir_path, file)
                dest_file = os.path.join(val_class_dest, file)
                shutil.copy(src_file, dest_file)
            print(f"Copied {num_images} val images for class '{subdir}'.")
        else:
            print(f"Error: Not enough val files for '{subdir}'. Requested: {num_images}, Available: {len(val_files)}")
            continue  # Skip to the next class

print("Image copying completed.")

