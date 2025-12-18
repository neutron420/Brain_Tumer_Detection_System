import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tf_keras_vis.gradcam import Gradcam
from tf_keras_vis.utils.model_modifiers import ReplaceToLinear
from tf_keras_vis.utils.scores import CategoricalScore

# ======================
# PATHS
# ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "baseline_brain_tumor_cnn.h5")
IMAGE_PATH = os.path.join(BASE_DIR, "test_image.png")

IMG_SIZE = 224
CLASS_NAMES = ["glioma", "meningioma", "pituitary"]

# ======================
# LOAD SEQUENTIAL MODEL
# ======================
seq_model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Sequential model loaded")

# ======================
# CONVERT TO FUNCTIONAL (CRITICAL FIX)
# ======================
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
x = inputs
for layer in seq_model.layers:
    x = layer(x)

model = tf.keras.Model(inputs, x)
print("✅ Converted to Functional model")

# ======================
# LOAD IMAGE
# ======================
img = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img / 255.0

input_tensor = np.expand_dims(img, axis=(0, -1)).astype(np.float32)

# ======================
# PREDICTION
# ======================
preds = model.predict(input_tensor)
class_index = np.argmax(preds[0])
confidence = preds[0][class_index] * 100

print(f"\n🧠 Prediction: {CLASS_NAMES[class_index]}")
print(f"📊 Confidence: {confidence:.2f}%")

# ======================
# GRAD-CAM (tf-keras-vis)
# ======================
score = CategoricalScore(class_index)

gradcam = Gradcam(
    model,
    model_modifier=ReplaceToLinear(),
    clone=True
)

cam = gradcam(
    score,
    input_tensor,
    penultimate_layer=-1   # last Conv layer automatically
)

heatmap = cam[0]
heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
heatmap = np.maximum(heatmap, 0)
heatmap /= heatmap.max()

# ======================
# VISUALIZATION
# ======================
heatmap_color = cv2.applyColorMap(
    np.uint8(255 * heatmap),
    cv2.COLORMAP_JET
)

orig_img = cv2.cvtColor(np.uint8(img * 255), cv2.COLOR_GRAY2BGR)
overlay = cv2.addWeighted(orig_img, 0.6, heatmap_color, 0.4, 0)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Original MRI")
plt.imshow(orig_img, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Grad-CAM Heatmap")
plt.imshow(heatmap_color)
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Overlay (Explainable AI)")
plt.imshow(overlay)
plt.axis("off")

plt.tight_layout()
plt.show()
