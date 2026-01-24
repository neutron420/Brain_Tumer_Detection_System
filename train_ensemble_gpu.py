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

print("Checking for GPU...")

gpus = tf.config.list_physical_devices('GPU')
if len(gpus) == 0:
    print("No GPU found, using CPU instead (will be slower)")
    print("Make sure CUDA and cuDNN are installed if you want GPU training")
    BATCH_SIZE = 32
    USE_MIXED_PRECISION = False
else:
    print(f"Found {len(gpus)} GPU(s)")
    for i, gpu in enumerate(gpus):
        print(f"  GPU {i}: {gpu.name}")
    
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("GPU memory growth enabled")
    except:
        pass
    
    # Use smaller batch size for GPUs with limited memory (like RTX 3050 Laptop with ~2GB)
    # Batch size 64 was causing OOM, so reducing to 16
    BATCH_SIZE = 16
    print(f"Using batch size {BATCH_SIZE} to fit GPU memory constraints")
    
    USE_MIXED_PRECISION = True
    if USE_MIXED_PRECISION:
        try:
            policy = tf.keras.mixed_precision.Policy('mixed_float16')
            tf.keras.mixed_precision.set_global_policy(policy)
            print("Mixed precision enabled - training will be 2x faster!")
        except:
            print("Mixed precision not available, using regular precision")
            USE_MIXED_PRECISION = False

print()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "processed_dataset")

IMG_SIZE = 224
EPOCHS = 100
NUM_MODELS = 5

CLASS_NAMES = ["glioma", "meningioma", "pituitary"]

def get_data_generators(augmentation_level="medium"):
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
    else:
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
    
    return train_data, val_data

def build_model_1():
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
        Dense(3, activation="softmax", dtype='float32')
    ])
    return model

def build_model_2():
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
    model = Sequential([
        SeparableConv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        BatchNormalization(),
        SeparableConv2D(32, (3,3), activation="relu"),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.2),
        
        SeparableConv2D(64, (3,3), activation="relu"),
        BatchNormalization(),
        SeparableConv2D(64, (3,3), activation="relu"),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),
        
        SeparableConv2D(128, (3,3), activation="relu"),
        BatchNormalization(),
        SeparableConv2D(128, (3,3), activation="relu"),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),
        
        SeparableConv2D(256, (3,3), activation="relu"),
        BatchNormalization(),
        SeparableConv2D(256, (3,3), activation="relu"),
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

def train_model(model_num, model_builder, augmentation_level="medium"):
    print(f"\nStarting training for model {model_num} out of {NUM_MODELS}")
    print("-" * 70)
    
    model = model_builder()
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    train_data, val_data = get_data_generators(augmentation_level)
    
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
    
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    model.save(f'ensemble_model_{model_num}_final.h5')
    
    with open(f'ensemble_history_{model_num}.pkl', 'wb') as f:
        pickle.dump(history.history, f)
    
    best_val_acc = max(history.history['val_accuracy'])
    print(f"\nModel {model_num} finished! Best accuracy: {best_val_acc*100:.2f}%")
    
    return model, best_val_acc

def ensemble_predict(models, data_generator):
    all_predictions = []
    
    for i, model in enumerate(models):
        print(f"Getting predictions from model {i+1}...")
        predictions = model.predict(data_generator, verbose=0)
        all_predictions.append(predictions)
    
    ensemble_pred = np.mean(all_predictions, axis=0)
    return ensemble_pred

def evaluate_ensemble(models):
    print("\nEvaluating the ensemble model...")
    print("-" * 70)
    
    _, val_data = get_data_generators("medium")
    
    y_true = []
    for i in range(len(val_data)):
        _, batch_y = val_data[i]
        y_true.extend(np.argmax(batch_y, axis=1))
    y_true = np.array(y_true)
    
    ensemble_pred_proba = ensemble_predict(models, val_data)
    ensemble_pred = np.argmax(ensemble_pred_proba, axis=1)
    
    accuracy = accuracy_score(y_true, ensemble_pred)
    
    print(f"\nEnsemble accuracy: {accuracy*100:.2f}%")
    print("\nDetailed results:")
    print("-" * 70)
    print(classification_report(y_true, ensemble_pred, target_names=CLASS_NAMES))
    
    return accuracy

if __name__ == "__main__":
    print("\n" + "="*70)
    print("Starting ensemble training for 95-98% accuracy")
    print("="*70)
    print(f"Will train {NUM_MODELS} different models")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Mixed precision: {'enabled (2x faster!)' if USE_MIXED_PRECISION else 'disabled'}")
    print(f"Expected time: 2-4 hours with GPU (8-12 hours on CPU)")
    print("="*70)
    
    model_configs = [
        (build_model_1, "aggressive"),
        (build_model_2, "medium"),
        (build_model_3, "medium"),
        (build_model_4, "light"),
        (build_model_5, "aggressive")
    ]
    
    trained_models = []
    individual_accuracies = []
    
    for i, (model_builder, aug_level) in enumerate(model_configs, 1):
        model_file = f'ensemble_model_{i}.h5'
        history_file = f'ensemble_history_{i}.pkl'
        
        # Skip models 1 and 2 if they already exist
        if i <= 2 and os.path.exists(model_file):
            print(f"\nSkipping model {i} - already trained")
            print(f"Loading model from {model_file}")
            print("-" * 70)
            
            # Load the saved model
            model = tf.keras.models.load_model(model_file)
            trained_models.append(model)
            
            # Try to load accuracy from history file
            if os.path.exists(history_file):
                with open(history_file, 'rb') as f:
                    history = pickle.load(f)
                best_acc = max(history['val_accuracy'])
                print(f"Model {i} loaded! Best accuracy: {best_acc*100:.2f}%")
            else:
                # Evaluate to get current accuracy
                _, val_data = get_data_generators(aug_level)
                val_loss, val_acc = model.evaluate(val_data, verbose=0)
                best_acc = val_acc
                print(f"Model {i} loaded! Current accuracy: {best_acc*100:.2f}%")
            
            individual_accuracies.append(best_acc)
        else:
            # Train the model normally
            model, best_acc = train_model(i, model_builder, aug_level)
            trained_models.append(model)
            individual_accuracies.append(best_acc)
    
    print("\n" + "="*70)
    print("Individual model results:")
    print("="*70)
    for i, acc in enumerate(individual_accuracies, 1):
        print(f"Model {i}: {acc*100:.2f}%")
    print(f"Average: {np.mean(individual_accuracies)*100:.2f}%")
    
    ensemble_accuracy = evaluate_ensemble(trained_models)
    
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
    print("Training complete!")
    print("="*70)
    print("Individual model accuracies:")
    for i, acc in enumerate(individual_accuracies, 1):
        print(f"  Model {i}: {acc*100:.2f}%")
    print(f"\nFinal ensemble accuracy: {ensemble_accuracy*100:.2f}%")
    
    if ensemble_accuracy >= 0.98:
        print("\nAwesome! Got 98%+ accuracy!")
    elif ensemble_accuracy >= 0.95:
        print(f"\nGreat! Got {ensemble_accuracy*100:.2f}% accuracy")
    else:
        print(f"\nCurrent accuracy: {ensemble_accuracy*100:.2f}%")
        print("You can try training for more epochs or adding more models")
    
    print("\nAll models saved as: ensemble_model_1.h5 through ensemble_model_5.h5")
    print("Use these models together for predictions")
