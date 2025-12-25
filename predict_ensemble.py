"""
Use trained ensemble models for predictions
Loads all ensemble models and combines their predictions
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "processed_dataset")

IMG_SIZE = 224
BATCH_SIZE = 32
NUM_MODELS = 5
CLASS_NAMES = ["glioma", "meningioma", "pituitary"]

def load_ensemble_models():
    """Load all trained ensemble models"""
    models = []
    
    for i in range(1, NUM_MODELS + 1):
        model_path = os.path.join(BASE_DIR, f'ensemble_model_{i}.h5')
        if os.path.exists(model_path):
            print(f"[INFO] Loading Model {i}...")
            model = load_model(model_path)
            models.append(model)
        else:
            print(f"[WARNING] Model {i} not found at {model_path}")
    
    if len(models) == 0:
        print("[ERROR] No ensemble models found!")
        print("[INFO] Please train the ensemble first using train_ensemble.py")
        return None
    
    print(f"\n[SUCCESS] Loaded {len(models)} models for ensemble")
    return models

def ensemble_predict(models, data_generator):
    """Combine predictions from all models"""
    all_predictions = []
    
    for i, model in enumerate(models, 1):
        print(f"[INFO] Getting predictions from Model {i}...")
        predictions = model.predict(data_generator, verbose=0)
        all_predictions.append(predictions)
    
    # Average predictions
    ensemble_pred = np.mean(all_predictions, axis=0)
    return ensemble_pred

def predict_single_image(models, image_path):
    """Predict a single image using ensemble"""
    import cv2
    
    # Load and preprocess image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[ERROR] Could not load image: {image_path}")
        return None
    
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=(0, -1))
    
    # Get predictions from all models
    all_predictions = []
    for model in models:
        pred = model.predict(img, verbose=0)
        all_predictions.append(pred)
    
    # Average predictions
    ensemble_pred = np.mean(all_predictions, axis=0)[0]
    
    # Get result
    class_idx = np.argmax(ensemble_pred)
    confidence = ensemble_pred[class_idx] * 100
    
    return {
        'class': CLASS_NAMES[class_idx],
        'confidence': confidence,
        'probabilities': {CLASS_NAMES[i]: ensemble_pred[i]*100 for i in range(3)}
    }

def evaluate_ensemble_on_test(models):
    """Evaluate ensemble on test/validation set"""
    print("\n" + "="*70)
    print("Evaluating Ensemble on Validation Set")
    print("="*70)
    
    # Get validation data
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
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
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    
    accuracy = accuracy_score(y_true, ensemble_pred)
    
    print(f"\n[SUCCESS] Ensemble Validation Accuracy: {accuracy*100:.2f}%")
    print("\n" + "="*70)
    print("Classification Report:")
    print("="*70)
    print(classification_report(y_true, ensemble_pred, target_names=CLASS_NAMES))
    
    print("\n" + "="*70)
    print("Confusion Matrix:")
    print("="*70)
    cm = confusion_matrix(y_true, ensemble_pred)
    print(cm)
    
    return accuracy

if __name__ == "__main__":
    print("\n" + "="*70)
    print("ENSEMBLE PREDICTION SYSTEM")
    print("="*70)
    
    # Load models
    models = load_ensemble_models()
    if models is None:
        exit()
    
    # Evaluate on validation set
    accuracy = evaluate_ensemble_on_test(models)
    
    print("\n" + "="*70)
    print("ENSEMBLE EVALUATION COMPLETE")
    print("="*70)
    print(f"Final Ensemble Accuracy: {accuracy*100:.2f}%")
    
    if accuracy >= 0.98:
        print("\n[SUCCESS] 98%+ accuracy achieved!")
    elif accuracy >= 0.95:
        print("\n[SUCCESS] 95%+ accuracy achieved!")
    
    print("\n[INFO] To predict a single image, use:")
    print("  result = predict_single_image(models, 'path/to/image.png')")
    print("  print(result)")

