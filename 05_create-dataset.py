import os
import shutil
from sklearn.model_selection import train_test_split

SRC_DIR = "D:/dlearning-experiment/rescaled-images"
TAR_DIR = "D:/dlearning-experiment/dataset"


VALIDATION_SIZE = 55
TEST_SIZE = 25
TRAIN_SIZE = 50

os.makedirs(TAR_DIR, exist_ok=True)
os.makedirs(os.path.join(TAR_DIR, 'train'), exist_ok=True)
os.makedirs(os.path.join(TAR_DIR, 'test'), exist_ok=True)
os.makedirs(os.path.join(TAR_DIR, 'val'), exist_ok=True)

subdirectories = os.listdir(SRC_DIR)


def copy_images(images, directory):
    os.makedirs(directory, exist_ok=True)
    for image in images:
        dest_file = os.path.join(directory, os.path.basename(image))
        shutil.copy(image, dest_file)


for subdir in subdirectories:
    subdir_path = os.path.join(SRC_DIR, subdir)

    all_images = [os.path.join(subdir_path, file) for file in os.listdir(subdir_path) if file.endswith('.jpg')]

    train_images, test_val_images = train_test_split(all_images, test_size=(TEST_SIZE + VALIDATION_SIZE), random_state=42)
    val_images, test_images = train_test_split(test_val_images, test_size=TEST_SIZE, random_state=42)
    train_images = train_images[:TRAIN_SIZE]  # Limit train set size to 300 images

    train_dest = os.path.join(TAR_DIR, 'train', subdir)
    test_dest = os.path.join(TAR_DIR, 'test', subdir)
    val_dest = os.path.join(TAR_DIR, 'val', subdir)

    copy_images(train_images, train_dest)
    copy_images(test_images, test_dest)
    copy_images(val_images, val_dest)
