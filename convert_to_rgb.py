

import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GRAYSCALE_DIR = os.path.join(BASE_DIR, "processed_dataset")
RGB_DIR = os.path.join(BASE_DIR, "processed_dataset_rgb")

CLASS_NAMES = ["glioma", "meningioma", "pituitary"]

print("[INFO] Converting grayscale images to RGB format...")

for class_name in CLASS_NAMES:
    input_dir = os.path.join(GRAYSCALE_DIR, class_name)
    output_dir = os.path.join(RGB_DIR, class_name)
    
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(input_dir):
        print(f"[WARNING] {input_dir} not found, skipping...")
        continue
    
    files = [f for f in os.listdir(input_dir) if f.endswith('.png')]
    print(f"[INFO] Processing {len(files)} images from {class_name}...")
    
    for file in files:
        img_path = os.path.join(input_dir, file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        # Convert grayscale to RGB (3 channels)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        
        output_path = os.path.join(output_dir, file)
        cv2.imwrite(output_path, img_rgb)
    
    print(f"[SUCCESS] Converted {len(files)} images for {class_name}")

print("\n[SUCCESS] All images converted to RGB format!")
print(f"[INFO] RGB images saved in: {RGB_DIR}")
print("[INFO] You can now use train_transfer_learning.py with RGB dataset")

