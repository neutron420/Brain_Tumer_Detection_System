"""
Transfer Learning Approach for 98%+ Accuracy
Uses pre-trained models (ResNet50, VGG16, or EfficientNet) as feature extractors
"""

import os
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, VGG16, EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "processed_dataset")

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = 3

# ============================================================================
# DATA AUGMENTATION
# ============================================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Use RGB mode - if you have grayscale, convert first using convert_to_rgb.py
# Or use grayscale and convert in preprocessing
USE_RGB = True  # Set to False to use grayscale with conversion

if USE_RGB:
    color_mode = "rgb"
    input_channels = 3
else:
    color_mode = "grayscale"
    input_channels = 1

train_data = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode=color_mode,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_data = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode=color_mode,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# ============================================================================
# TRANSFER LEARNING MODEL - Choose one:
# ============================================================================
# Option 1: ResNet50 (Recommended - Good balance)
print("\n[INFO] Building ResNet50 Transfer Learning Model...")
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, input_channels)
)

# Option 2: VGG16 (Uncomment to use instead)
# base_model = VGG16(
#     weights='imagenet',
#     include_top=False,
#     input_shape=(IMG_SIZE, IMG_SIZE, 3)
# )

# Option 3: EfficientNetB0 (Uncomment to use instead - Very efficient)
# base_model = EfficientNetB0(
#     weights='imagenet',
#     include_top=False,
#     input_shape=(IMG_SIZE, IMG_SIZE, 3)
# )

# Freeze base model layers
base_model.trainable = False

# ============================================================================
# ADD CUSTOM CLASSIFICATION HEAD
# ============================================================================
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
predictions = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# ============================================================================
# COMPILE MODEL
# ============================================================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================================================
# CALLBACKS
# ============================================================================
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_accuracy',
        factor=0.5,
        patience=5,
        min_lr=0.00001,
        verbose=1
    ),
    ModelCheckpoint(
        'best_transfer_learning_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# ============================================================================
# PHASE 1: Train only the top layers
# ============================================================================
print("\n" + "="*70)
print("Phase 1: Training Top Layers (Base model frozen)")
print("="*70)

history1 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,  # First phase
    callbacks=callbacks,
    verbose=1
)

# ============================================================================
# PHASE 2: Fine-tune the entire model (unfreeze some layers)
# ============================================================================
print("\n" + "="*70)
print("Phase 2: Fine-tuning (Unfreezing last layers)")
print("="*70)

# Unfreeze last few layers for fine-tuning
base_model.trainable = True
for layer in base_model.layers[:-20]:  # Freeze all but last 20 layers
    layer.trainable = False

# Recompile with lower learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),  # Lower LR for fine-tuning
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=30,  # Second phase
    callbacks=callbacks,
    verbose=1,
    initial_epoch=len(history1.history['accuracy'])
)

# ============================================================================
# COMBINE HISTORIES
# ============================================================================
combined_history = {
    'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
    'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy'],
    'loss': history1.history['loss'] + history2.history['loss'],
    'val_loss': history1.history['val_loss'] + history2.history['val_loss']
}

# ============================================================================
# SAVE MODEL AND HISTORY
# ============================================================================
model.save("baseline_brain_tumor_cnn.h5")
print("\n[SUCCESS] Model saved as baseline_brain_tumor_cnn.h5")

with open("training_history.pkl", "wb") as f:
    pickle.dump(combined_history, f)
print("[SUCCESS] Training history saved")

# Print results
best_val_acc = max(combined_history['val_accuracy'])
final_val_acc = combined_history['val_accuracy'][-1]

print("\n" + "="*70)
print("Training Results:")
print("="*70)
print(f"Best Validation Accuracy: {best_val_acc*100:.2f}%")
print(f"Final Validation Accuracy: {final_val_acc*100:.2f}%")
print("="*70)

if best_val_acc >= 0.98:
    print("\n[SUCCESS] Target accuracy of 98%+ achieved!")
else:
    print(f"\n[INFO] Current: {best_val_acc*100:.2f}%")

