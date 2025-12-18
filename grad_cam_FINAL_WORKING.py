import os
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

# ======================
# PATHS
# ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "baseline_brain_tumor_cnn.h5")
DATASET_DIR = os.path.join(BASE_DIR, "processed_dataset")

IMG_SIZE = 224
NUM_CLASSES = 3

# ======================
# BUILD FUNCTIONAL CNN (SAME AS TRAINING)
# ======================
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

x = tf.keras.layers.Conv2D(32, (3,3), activation="relu")(inputs)
x = tf.keras.layers.MaxPooling2D()(x)

x = tf.keras.layers.Conv2D(64, (3,3), activation="relu")(x)
x = tf.keras.layers.MaxPooling2D()(x)

x = tf.keras.layers.Conv2D(128, (3,3), activation="relu", name="last_conv")(x)
x = tf.keras.layers.MaxPooling2D()(x)

x = tf.keras.layers.Flatten()(x)
x = tf.keras.layers.Dense(128, activation="relu")(x)
x = tf.keras.layers.Dropout(0.5)(x)

outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

# ======================
# LOAD TRAINED WEIGHTS
# ======================
model.load_weights(WEIGHTS_PATH)

print("✅ Functional model rebuilt & weights loaded")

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

# ======================
# LOAD IMAGE
# ======================
class_name = "glioma"
img_file = os.listdir(os.path.join(DATASET_DIR, class_name))[0]
img_path = os.path.join(DATASET_DIR, class_name, img_file)

img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img / 255.0

input_img = np.expand_dims(img, axis=(0, -1)).astype(np.float32)

# ======================
# GRAD-CAM COMPUTATION (WILL WORK)
# ======================
with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(input_img)
    class_idx = tf.argmax(predictions[0])
    loss = predictions[:, class_idx]

grads = tape.gradient(loss, conv_outputs)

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

orig_img = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
overlay = cv2.addWeighted(orig_img, 0.6, heatmap_color, 0.4, 0)

# ======================
# DISPLAY
# ======================
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.title("Original MRI")
plt.imshow(orig_img, cmap="gray")
plt.axis("off")

plt.subplot(1,3,2)
plt.title("Grad-CAM Heatmap")
plt.imshow(heatmap_color)
plt.axis("off")

plt.subplot(1,3,3)
plt.title("Overlay (Explainable AI)")
plt.imshow(overlay)
plt.axis("off")

plt.tight_layout()
plt.show()
