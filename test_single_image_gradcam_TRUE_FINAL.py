import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# ======================
# PATHS
# ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "baseline_brain_tumor_cnn.h5")
IMAGE_PATH = os.path.join(BASE_DIR, "test_image.png")

IMG_SIZE = 224
CLASS_NAMES = ["glioma", "meningioma", "pituitary"]

# ======================
# LOAD MODEL AND REBUILD AS FUNCTIONAL
# ======================
loaded_model = tf.keras.models.load_model(MODEL_PATH)
loaded_model.trainable = False

# ======================
# BUILD FUNCTIONAL CNN (SAME AS TRAINING) - Rebuild from scratch
# ======================
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

x = tf.keras.layers.Conv2D(32, (3,3), activation="relu")(inputs)
x = tf.keras.layers.MaxPooling2D(2,2)(x)

x = tf.keras.layers.Conv2D(64, (3,3), activation="relu")(x)
x = tf.keras.layers.MaxPooling2D(2,2)(x)

x = tf.keras.layers.Conv2D(128, (3,3), activation="relu", name="last_conv")(x)
x = tf.keras.layers.MaxPooling2D(2,2)(x)

x = tf.keras.layers.Flatten()(x)
x = tf.keras.layers.Dense(128, activation="relu")(x)
x = tf.keras.layers.Dropout(0.5)(x)
outputs = tf.keras.layers.Dense(3, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

# ======================
# COPY WEIGHTS FROM LOADED MODEL
# ======================
model.set_weights(loaded_model.get_weights())
model.trainable = False
print("[SUCCESS] Functional model built & weights loaded")

# ======================
# GRAD-CAM MODEL
# ======================
grad_model = tf.keras.Model(
    inputs=model.input,
    outputs=[
        model.get_layer("last_conv").output,
        model.output
    ]
)
print("[SUCCESS] Grad-CAM model created")

# ======================
# LOAD IMAGE
# ======================
img = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img / 255.0

input_tensor = tf.convert_to_tensor(
    np.expand_dims(img, axis=(0, -1)),
    dtype=tf.float32
)

# ======================
# GRAD-CAM
# ======================
with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(input_tensor, training=True)
    class_idx = tf.argmax(predictions[0])
    loss = predictions[:, class_idx]

grads = tape.gradient(loss, conv_outputs)

if grads is None:
    raise RuntimeError("❌ Gradients are None — this should NEVER happen now")

# ======================
# HEATMAP
# ======================
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
conv_outputs = conv_outputs[0]

heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
heatmap = tf.maximum(heatmap, 0)
heatmap /= tf.reduce_max(heatmap)
heatmap = heatmap.numpy()

# ======================
# VISUALIZATION
# ======================
heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
heatmap_color = cv2.applyColorMap(
    np.uint8(255 * heatmap),
    cv2.COLORMAP_JET
)

orig_img = cv2.cvtColor(np.uint8(img * 255), cv2.COLOR_GRAY2BGR)
overlay = cv2.addWeighted(orig_img, 0.6, heatmap_color, 0.4, 0)

# ======================
# DISPLAY
# ======================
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

# Save figure for research paper
FIGURES_DIR = os.path.join(BASE_DIR, "research_figures")
os.makedirs(FIGURES_DIR, exist_ok=True)
plt.savefig(os.path.join(FIGURES_DIR, "Figure4_GradCAM_Visualization.png"), dpi=300, bbox_inches='tight')
print(f"\n[SUCCESS] Figure 4 saved to {FIGURES_DIR}/Figure4_GradCAM_Visualization.png")
plt.show()

# ======================
# PREDICTION
# ======================
probs = tf.nn.softmax(predictions[0]).numpy()
pred_class = CLASS_NAMES[np.argmax(probs)]
confidence = np.max(probs) * 100

print(f"\n[INFO] Prediction: {pred_class}")
print(f"[INFO] Confidence: {confidence:.2f}%")
