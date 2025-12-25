
import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, 
    BatchNormalization, GlobalAveragePooling2D,
    SeparableConv2D, AveragePooling2D
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ============================================================================
# GPU CONFIGURATION
# ============================================================================
print("="*70)
print("GPU CONFIGURATION")
print("="*70)

# Check for GPU
gpus = tf.config.list_physical_devices('GPU')
if len(gpus) == 0:
    print("[WARNING] No GPU detected! Using CPU (slower)")
    print("[INFO] For GPU training, ensure CUDA and cuDNN are installed")
    BATCH_SIZE = 32  # Smaller batch for CPU
    USE_MIXED_PRECISION = False
else:
    print(f"[SUCCESS] Found {len(gpus)} GPU(s)")
    for i, gpu in enumerate(gpus):
        print(f"  GPU {i}: {gpu.name}")
    
    # Enable GPU memory growth (prevents allocating all memory at once)
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("[INFO] GPU memory growth enabled")
    except:
        pass
    
    # Enable mixed precision for 2x speedup
    USE_MIXED_PRECISION = True
    if USE_MIXED_PRECISION:
        try:
            policy = tf.keras.mixed_precision.Policy('mixed_float16')
            tf.keras.mixed_precision.set_global_policy(policy)
            print("[SUCCESS] Mixed precision (FP16) enabled - 2x faster training!")
        except:
            print("[INFO] Mixed precision not available, using FP32")
            USE_MIXED_PRECISION = False
    
    # Larger batch size for GPU
    BATCH_SIZE = 64  # Can increase to 128 if you have more GPU memory

print("="*70 + "\n")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "processed_dataset")

IMG_SIZE = 224
EPOCHS = 100
NUM_MODELS = 5

CLASS_NAMES = ["glioma", "meningioma", "pituitary"]

# ============================================================================
# DATA GENERATORS (Optimized for GPU)
# ============================================================================
def get_data_generators(augmentation_level="medium"):
    """Get data generators with different augmentation levels"""
    
    if augmentation_level == "aggressive":
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2,
            rotation_range=25,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            brightness_range=[0.7, 1.3],
            fill_mode='nearest',
            preprocessing_function=None
        )
    elif augmentation_level == "medium":
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2,
            rotation_range=20,
            width_shift_range=0.15,
            height_shift_range=0.15,
            shear_range=0.15,
            zoom_range=0.15,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
    else:  # light
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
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
        shuffle=True,
        workers=4,  # Parallel data loading
        use_multiprocessing=True
    )
    
    val_data = val_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        workers=4,
        use_multiprocessing=True
    )
    
    return train_data, val_data

# ============================================================================
# MODEL ARCHITECTURES (Same as regular ensemble)
# ============================================================================

def build_model_1():
    """Deep CNN with Global Average Pooling"""
    model = Sequential([
        Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1),
               kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(32, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.2),
        
        Conv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),
        
        Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),
        
        Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.4),
        
        GlobalAveragePooling2D(),
        Dense(512, activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(3, activation="softmax", dtype='float32')  # Output in float32 for mixed precision
    ])
    return model

def build_model_2():
    """Wider CNN with more filters"""
    model = Sequential([
        Conv2D(64, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1),
               kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.2),
        
        Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),
        
        Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),
        
        Conv2D(512, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(512, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.4),
        
        GlobalAveragePooling2D(),
        Dense(512, activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(3, activation="softmax", dtype='float32')
    ])
    return model

def build_model_3():
    """CNN with Separable Convolutions"""
    model = Sequential([
        SeparableConv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1),
                        kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        SeparableConv2D(32, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.2),
        
        SeparableConv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        SeparableConv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),
        
        SeparableConv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        SeparableConv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),
        
        SeparableConv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        SeparableConv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.4),
        
        GlobalAveragePooling2D(),
        Dense(512, activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(3, activation="softmax", dtype='float32')
    ])
    return model

def build_model_4():
    """CNN with Average Pooling"""
    model = Sequential([
        Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1),
               kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(32, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        AveragePooling2D(2,2),
        Dropout(0.2),
        
        Conv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        AveragePooling2D(2,2),
        Dropout(0.3),
        
        Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        AveragePooling2D(2,2),
        Dropout(0.3),
        
        Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        AveragePooling2D(2,2),
        Dropout(0.4),
        
        GlobalAveragePooling2D(),
        Dense(512, activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(3, activation="softmax", dtype='float32')
    ])
    return model

def build_model_5():
    """Very Deep CNN with Flatten"""
    model = Sequential([
        Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1),
               kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(32, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.2),
        
        Conv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(64, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),
        
        Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(128, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),
        
        Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Conv2D(256, (3,3), activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.4),
        
        Flatten(),
        Dense(512, activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(128, activation="relu", kernel_regularizer=l2(0.0001)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(3, activation="softmax", dtype='float32')
    ])
    return model

# ============================================================================
# TRAIN INDIVIDUAL MODELS
# ============================================================================

def train_model(model_num, model_builder, augmentation_level="medium"):
    """Train a single model"""
    
    print("\n" + "="*70)
    print(f"Training Model {model_num}/{NUM_MODELS} (GPU Optimized)")
    print("="*70)
    
    # Build model
    model = model_builder()
    
    # Compile with GPU-optimized settings
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    
    # For mixed precision, loss scaling is handled automatically
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # Get data
    train_data, val_data = get_data_generators(augmentation_level)
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=15,
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),
        ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.3,
            patience=7,
            min_lr=0.000001,
            verbose=1,
            mode='max'
        ),
        ModelCheckpoint(
            f'ensemble_model_{model_num}.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        )
    ]
    
    # Train
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save(f'ensemble_model_{model_num}_final.h5')
    
    # Save history
    with open(f'ensemble_history_{model_num}.pkl', 'wb') as f:
        pickle.dump(history.history, f)
    
    best_val_acc = max(history.history['val_accuracy'])
    print(f"\n[SUCCESS] Model {model_num} trained. Best Val Accuracy: {best_val_acc*100:.2f}%")
    
    return model, best_val_acc

# ============================================================================
# ENSEMBLE PREDICTION
# ============================================================================

def ensemble_predict(models, data_generator):
    """Combine predictions from all models"""
    all_predictions = []
    
    for i, model in enumerate(models):
        print(f"[INFO] Getting predictions from Model {i+1}...")
        predictions = model.predict(data_generator, verbose=0)
        all_predictions.append(predictions)
    
    # Average predictions
    ensemble_pred = np.mean(all_predictions, axis=0)
    return ensemble_pred

def evaluate_ensemble(models):
    """Evaluate ensemble on validation set"""
    print("\n" + "="*70)
    print("Evaluating Ensemble")
    print("="*70)
    
    # Get validation data
    _, val_data = get_data_generators("medium")
    
    # Get true labels
    y_true = []
    for i in range(len(val_data)):
        _, batch_y = val_data[i]
        y_true.extend(np.argmax(batch_y, axis=1))
    y_true = np.array(y_true)
    
    # Get ensemble predictions
    ensemble_pred_proba = ensemble_predict(models, val_data)
    ensemble_pred = np.argmax(ensemble_pred_proba, axis=1)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_true, ensemble_pred)
    
    print(f"\n[SUCCESS] Ensemble Validation Accuracy: {accuracy*100:.2f}%")
    print("\n" + "="*70)
    print("Classification Report:")
    print("="*70)
    print(classification_report(y_true, ensemble_pred, target_names=CLASS_NAMES))
    
    return accuracy

# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("GPU-OPTIMIZED ENSEMBLE TRAINING FOR 95-98%+ ACCURACY")
    print("="*70)
    print(f"This will train {NUM_MODELS} different models")
    print(f"Batch Size: {BATCH_SIZE} (optimized for GPU)")
    print(f"Mixed Precision: {'Enabled (2x faster!)' if USE_MIXED_PRECISION else 'Disabled'}")
    print(f"Expected time: 2-4 hours with GPU (vs 8-12 hours on CPU)")
    print("="*70)
    
    # Model builders and configurations
    model_configs = [
        (build_model_1, "aggressive"),
        (build_model_2, "medium"),
        (build_model_3, "medium"),
        (build_model_4, "light"),
        (build_model_5, "aggressive")
    ]
    
    trained_models = []
    individual_accuracies = []
    
    # Train each model
    for i, (model_builder, aug_level) in enumerate(model_configs, 1):
        model, best_acc = train_model(i, model_builder, aug_level)
        trained_models.append(model)
        individual_accuracies.append(best_acc)
    
    # Print individual results
    print("\n" + "="*70)
    print("Individual Model Results:")
    print("="*70)
    for i, acc in enumerate(individual_accuracies, 1):
        print(f"Model {i}: {acc*100:.2f}%")
    print(f"Average: {np.mean(individual_accuracies)*100:.2f}%")
    
    # Evaluate ensemble
    ensemble_accuracy = evaluate_ensemble(trained_models)
    
    # Save ensemble info
    ensemble_info = {
        'individual_accuracies': individual_accuracies,
        'ensemble_accuracy': ensemble_accuracy,
        'num_models': NUM_MODELS,
        'batch_size': BATCH_SIZE,
        'mixed_precision': USE_MIXED_PRECISION
    }
    
    with open('ensemble_info.pkl', 'wb') as f:
        pickle.dump(ensemble_info, f)
    
    print("\n" + "="*70)
    print("ENSEMBLE TRAINING COMPLETE")
    print("="*70)
    print(f"Individual Model Accuracies:")
    for i, acc in enumerate(individual_accuracies, 1):
        print(f"  Model {i}: {acc*100:.2f}%")
    print(f"\nEnsemble Accuracy: {ensemble_accuracy*100:.2f}%")
    
    if ensemble_accuracy >= 0.98:
        print("\n[SUCCESS] Target accuracy of 98%+ achieved!")
    elif ensemble_accuracy >= 0.95:
        print(f"\n[SUCCESS] Excellent accuracy achieved: {ensemble_accuracy*100:.2f}%")
    else:
        print(f"\n[INFO] Current ensemble accuracy: {ensemble_accuracy*100:.2f}%")
        print("[INFO] Try training for more epochs or adding more models")
    
    print("\n[INFO] All models saved as: ensemble_model_1.h5 through ensemble_model_5.h5")
    print("[INFO] Use these models together for predictions")

