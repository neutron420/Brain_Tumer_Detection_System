"""
Improved CNN Training Script for 98%+ Accuracy
Includes: Data Augmentation, Learning Rate Scheduling, Early Stopping, Batch Normalization
"""

import os
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "processed_dataset")

IMG_SIZE = 224
BATCH_SIZE = 32  # Increased batch size
EPOCHS = 50  # More epochs with early stopping

# ============================================================================
# ENHANCED DATA AUGMENTATION FOR TRAINING
# ============================================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=15,          # Rotate images up to 15 degrees
    width_shift_range=0.1,      # Shift horizontally by 10%
    height_shift_range=0.1,     # Shift vertically by 10%
    shear_range=0.1,            # Shear transformation
    zoom_range=0.1,              # Zoom in/out by 10%
    horizontal_flip=True,        # Flip horizontally
    fill_mode='nearest'          # Fill mode for transformations
)

# Simple augmentation for validation (only rescaling)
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
# IMPROVED CNN ARCHITECTURE WITH BATCH NORMALIZATION
# ============================================================================
model = Sequential([
    # First Conv Block
    Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1),
           kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),
    
    # Second Conv Block
    Conv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),
    
    # Third Conv Block
    Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),
    
    # Fourth Conv Block (Additional)
    Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),
    
    # Dense Layers
    Flatten(),
    Dense(256, activation="relu", kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.5),
    Dense(128, activation="relu", kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.5),
    Dense(3, activation="softmax")
])

# ============================================================================
# COMPILE WITH ADAM OPTIMIZER (Lower initial learning rate)
# ============================================================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ============================================================================
# CALLBACKS FOR BETTER TRAINING
# ============================================================================
callbacks = [
    # Early stopping to prevent overfitting
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,  # Wait 10 epochs for improvement
        restore_best_weights=True,
        verbose=1
    ),
    
    # Reduce learning rate when validation accuracy plateaus
    ReduceLROnPlateau(
        monitor='val_accuracy',
        factor=0.5,  # Reduce LR by half
        patience=5,  # Wait 5 epochs
        min_lr=0.00001,
        verbose=1
    ),
    
    # Save best model
    ModelCheckpoint(
        'best_brain_tumor_cnn.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# ============================================================================
# TRAIN THE MODEL
# ============================================================================
print("\n" + "="*70)
print("Starting Training with Improved Architecture")
print("="*70)
print(f"Training samples: {train_data.samples}")
print(f"Validation samples: {val_data.samples}")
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

# Save training history
with open("training_history.pkl", "wb") as f:
    pickle.dump(history.history, f)
print("[SUCCESS] Training history saved to training_history.pkl")

# Print final metrics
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
else:
    print(f"\n[INFO] Current best: {best_val_acc*100:.2f}%. Continue training or try:")
    print("  - More data augmentation")
    print("  - Transfer learning (ResNet, VGG, etc.)")
    print("  - Ensemble methods")

