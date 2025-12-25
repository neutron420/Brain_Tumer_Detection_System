import os
import h5py
import numpy as np
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FOLDERS = [
    "brainTumorDataPublic_1-766",
    "brainTumorDataPublic_767-1532",
    "brainTumorDataPublic_1533-2298",
    "brainTumorDataPublic_2299-3064"
]

INPUT_BASE = os.path.join(BASE_DIR, "1512427")
OUTPUT_BASE = os.path.join(BASE_DIR, "processed_dataset")

label_map = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary"
}

# Create output directories
for class_name in label_map.values():
    class_dir = os.path.join(OUTPUT_BASE, class_name)
    os.makedirs(class_dir, exist_ok=True)

img_count = 0

for folder in DATA_FOLDERS:
    folder_path = os.path.join(INPUT_BASE, folder)
    files = [f for f in os.listdir(folder_path) if f.endswith(".mat")]

    for file in files:
        with h5py.File(os.path.join(folder_path, file), "r") as f:
            cjdata = f["cjdata"]
            image = np.array(cjdata["image"]).T
            label = int(np.array(cjdata["label"])[0][0])

        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        image = image.astype("uint8")

        class_name = label_map[label]
        save_path = os.path.join(
            OUTPUT_BASE,
            class_name,
            file.replace(".mat", ".png")
        )

        # Ensure directory exists (redundant but safe)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, image)
        img_count += 1

print(f"[SUCCESS] Conversion completed. Total images saved: {img_count}")
