"""
Advanced CNN Training for 98%+ Accuracy
Works with grayscale images - no conversion needed
Includes: Advanced augmentation, better architecture, ensemble-ready
"""

import os
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, 
    BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "processed_dataset")

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 100  # More epochs with early stopping

# ============================================================================
# AGGRESSIVE DATA AUGMENTATION
# ============================================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,          # Rotate up to 20 degrees
    width_shift_range=0.15,     # Shift horizontally
    height_shift_range=0.15,     # Shift vertically
    shear_range=0.15,            # Shear transformation
    zoom_range=0.15,              # Zoom in/out
    horizontal_flip=True,         # Flip horizontally
    vertical_flip=False,          # Don't flip vertically (brain images)
    brightness_range=[0.8, 1.2], # Adjust brightness
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_data = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# ============================================================================
# DEEPER CNN ARCHITECTURE WITH BETTER REGULARIZATION
# ============================================================================
model = Sequential([
    # Block 1
    Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1),
           kernel_regularizer=l2(0.0001)),
    BatchNormalization(),
    Conv2D(32, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.2),
    
    # Block 2
    Conv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
    BatchNormalization(),
    Conv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.3),
    
    # Block 3
    Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
    BatchNormalization(),
    Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.3),
    
    # Block 4
    Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
    BatchNormalization(),
    Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.4),
    
    # Global Average Pooling (better than Flatten)
    GlobalAveragePooling2D(),
    
    # Dense Layers
    Dense(512, activation="relu", kernel_regularizer=l2(0.0001)),
    BatchNormalization(),
    Dropout(0.5),
    Dense(256, activation="relu", kernel_regularizer=l2(0.0001)),
    BatchNormalization(),
    Dropout(0.5),
    Dense(3, activation="softmax")
])

# ============================================================================
# COMPILE WITH ADAM OPTIMIZER
# ============================================================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999),
    loss="categorical_crossentropy",
    metrics=["accuracy", "top_k_categorical_accuracy"]
)

model.summary()

# ============================================================================
# ADVANCED CALLBACKS
# ============================================================================
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=15,  # Wait 15 epochs
        restore_best_weights=True,
        verbose=1,
        mode='max'
    ),
    
    ReduceLROnPlateau(
        monitor='val_accuracy',
        factor=0.3,  # Reduce LR more aggressively
        patience=7,
        min_lr=0.000001,
        verbose=1,
        mode='max'
    ),
    
    ModelCheckpoint(
        'best_advanced_cnn.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
        mode='max'
    ),
    
    # TensorBoard for visualization (optional)
    # tf.keras.callbacks.TensorBoard(log_dir='./logs', histogram_freq=1)
]

# ============================================================================
# TRAIN THE MODEL
# ============================================================================
print("\n" + "="*70)
print("Advanced CNN Training for 98%+ Accuracy")
print("="*70)
print(f"Training samples: {train_data.samples}")
print(f"Validation samples: {val_data.samples}")
print(f"Architecture: Deeper CNN with BatchNorm + Regularization")
print("="*70 + "\n")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# ============================================================================
# SAVE MODEL AND HISTORY
# ============================================================================
model.save("baseline_brain_tumor_cnn.h5")
print("\n[SUCCESS] Model saved as baseline_brain_tumor_cnn.h5")

with open("training_history.pkl", "wb") as f:
    pickle.dump(history.history, f)
print("[SUCCESS] Training history saved")

# ============================================================================
# RESULTS
# ============================================================================
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
best_val_acc = max(history.history['val_accuracy'])

print("\n" + "="*70)
print("Training Results:")
print("="*70)
print(f"Final Training Accuracy: {final_train_acc*100:.2f}%")
print(f"Final Validation Accuracy: {final_val_acc*100:.2f}%")
print(f"Best Validation Accuracy: {best_val_acc*100:.2f}%")
print("="*70)

if best_val_acc >= 0.98:
    print("\n[SUCCESS] Target accuracy of 98%+ achieved!")
elif best_val_acc >= 0.95:
    print(f"\n[SUCCESS] Good accuracy achieved: {best_val_acc*100:.2f}%")
    print("[INFO] Try transfer learning for even better results")
else:
    print(f"\n[INFO] Current best: {best_val_acc*100:.2f}%")
    print("[INFO] Suggestions:")
    print("  1. Train for more epochs (increase patience)")
    print("  2. Try transfer learning approach")
    print("  3. Use ensemble of multiple models")

