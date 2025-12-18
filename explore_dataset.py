import os
import h5py
import numpy as np
import matplotlib.pyplot as plt

# Absolute-safe base path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "1512427",
    "brainTumorDataPublic_1-766"
)

print("Dataset path:", DATASET_PATH)

files = [f for f in os.listdir(DATASET_PATH) if f.endswith(".mat")]
print("Total .mat files:", len(files))

sample_file = files[0]
print("Sample file:", sample_file)

# Load MATLAB v7.3 file
with h5py.File(os.path.join(DATASET_PATH, sample_file), "r") as f:
    cjdata = f["cjdata"]

    # MRI image
    image = np.array(cjdata["image"]).T

    # Label
    label = int(np.array(cjdata["label"])[0][0])

# Display MRI
plt.imshow(image, cmap="gray")
plt.title("Brain MRI Sample")
plt.axis("off")
plt.show()

label_map = {
    1: "Meningioma",
    2: "Glioma",
    3: "Pituitary Tumor"
}

print("Tumor Class:", label_map[label])
