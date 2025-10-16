import os
import glob
import cv2
import numpy as np
import torch
from ultralytics import YOLO

RAW_BASE_DIR = "D:/dlearning-experiment/target-species"
RESULT_BASE_DIR = "D:/dlearning-experiment/masked-images"
MODEL_WEIGHTS = "./best.pt"  # this model was saved from the trained YOLO in segmentation code


def crop_mask_image(image_file, result_base_dir, model):
    results = model([image_file])
    if len(results) == 0 or results[0].masks is None:
        return
    result = results[0]
    masks = result.masks
    valid_mask_id = 0

    numpy_mask = masks.data[valid_mask_id, :, :].cpu().numpy()

    resized_mask = cv2.resize(numpy_mask, (result.orig_shape[1], result.orig_shape[0]), interpolation=cv2.INTER_NEAREST)
    resized_mask.astype(np.uint8)

    image = result.orig_img
    new_mask = resized_mask.astype(np.uint8)

    res = cv2.bitwise_and(image, image, mask=new_mask)

    x1, y1, x2, y2 = result.boxes.data[0].cpu().numpy().astype(int)[:4]
    cropped = res[y1:y2, x1:x2, :]

    result_file = os.path.join(result_base_dir, os.path.basename(image_file))
    cv2.imwrite(result_file, cropped)


def main(raw_base_dir=RAW_BASE_DIR, result_base_dir=RESULT_BASE_DIR, model_weights=MODEL_WEIGHTS):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = YOLO(model_weights).to(device)

    subdirs = [subdir for subdir in os.listdir(raw_base_dir) if os.path.isdir(os.path.join(raw_base_dir, subdir))]

    for subdir in subdirs:
        subdir_path = os.path.join(raw_base_dir, subdir)
        image_files = glob.glob(os.path.join(subdir_path, '*.jpg'))

        subdir_result_dir = os.path.join(result_base_dir, subdir)
        os.makedirs(subdir_result_dir, exist_ok=True)

        for image_file in image_files:
            crop_mask_image(image_file, subdir_result_dir, model)


if __name__ == "__main__":
    main()
