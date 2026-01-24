"""
Comprehensive Model Evaluation Script
Shows all metrics: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)
from sklearn.preprocessing import label_binarize

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "processed_dataset")
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_MODELS = 5
CLASS_NAMES = ["glioma", "meningioma", "pituitary"]

print("="*70)
print("ENSEMBLE MODEL EVALUATION - ALL METRICS")
print("="*70)

# Load all ensemble models
print(f"\n[INFO] Loading all {NUM_MODELS} ensemble models...")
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
    print("[INFO] Trying to load final models...")
    for i in range(1, NUM_MODELS + 1):
        model_path = os.path.join(BASE_DIR, f'ensemble_model_{i}_final.h5')
        if os.path.exists(model_path):
            print(f"[INFO] Loading Model {i} (final)...")
            model = load_model(model_path)
            models.append(model)
    
    if len(models) == 0:
        print("[ERROR] No models found! Please check your model files.")
        exit(1)

print(f"[SUCCESS] Loaded {len(models)} models for ensemble evaluation!")
print(f"[INFO] Using ensemble of {len(models)} models (combining predictions)")

# Load training history (use first model's history for visualization)
HISTORY_PATH = os.path.join(BASE_DIR, "ensemble_history_1.pkl")
print(f"\n[INFO] Loading training history from: {HISTORY_PATH}")
history = None
if os.path.exists(HISTORY_PATH):
    with open(HISTORY_PATH, 'rb') as f:
        history = pickle.load(f)
    
    if isinstance(history, dict):
        print("[SUCCESS] Training history loaded!")
        
        # Show final training metrics
        if 'val_accuracy' in history and len(history['val_accuracy']) > 0:
            final_train_acc = history['accuracy'][-1] if 'accuracy' in history else None
            final_val_acc = history['val_accuracy'][-1]
            print(f"\n[INFO] Model 1 - Final Training Accuracy: {final_train_acc*100:.2f}%" if final_train_acc else "")
            print(f"[INFO] Model 1 - Final Validation Accuracy: {final_val_acc*100:.2f}%")
    else:
        print("[WARNING] History file format not recognized")
        history = None
else:
    print("[WARNING] History file not found")
    history = None

# Prepare validation data
print(f"\n[INFO] Loading validation data from: {DATASET_DIR}")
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

print(f"[SUCCESS] Found {val_data.samples} validation samples")
print(f"[INFO] Class distribution: {val_data.class_indices}")

# Get ensemble predictions (combine all models)
print(f"\n[INFO] Computing ensemble predictions on validation set...")
print(f"[INFO] This will combine predictions from {len(models)} models...")

y_true = []
all_predictions = []

# Get predictions from each model
for i, model in enumerate(models, 1):
    print(f"[INFO] Getting predictions from Model {i}/{len(models)}...")
    model_predictions = []
    val_data.reset()  # Reset generator for each model
    
    for j in range(len(val_data)):
        batch_x, batch_y = val_data[j]
        batch_pred = model.predict(batch_x, verbose=0)
        if i == 1:  # Only collect true labels once
            y_true.extend(np.argmax(batch_y, axis=1))
        model_predictions.extend(batch_pred)
    
    all_predictions.append(model_predictions)

# Average predictions from all models (ensemble)
print(f"[INFO] Combining predictions from {len(models)} models...")
y_pred_proba = np.mean(all_predictions, axis=0)
y_true = np.array(y_true)
y_pred = np.argmax(y_pred_proba, axis=1)

# Calculate all metrics
print(f"\n[INFO] Calculating metrics...")

# Overall accuracy
accuracy = accuracy_score(y_true, y_pred)

# Per-class metrics
precision = precision_score(y_true, y_pred, average=None, zero_division=0)
recall = recall_score(y_true, y_pred, average=None, zero_division=0)
f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

# Macro averages
macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

# Weighted averages
weighted_precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
weighted_recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Print results
print("\n" + "="*70)
print("OVERALL PERFORMANCE")
print("="*70)
print(f"Accuracy: {accuracy*100:.2f}%")
print(f"\nMacro Averages:")
print(f"  Precision: {macro_precision*100:.2f}%")
print(f"  Recall: {macro_recall*100:.2f}%")
print(f"  F1-Score: {macro_f1*100:.2f}%")
print(f"\nWeighted Averages:")
print(f"  Precision: {weighted_precision*100:.2f}%")
print(f"  Recall: {weighted_recall*100:.2f}%")
print(f"  F1-Score: {weighted_f1*100:.2f}%")

print("\n" + "="*70)
print("PER-CLASS METRICS")
print("="*70)
print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
print("-"*70)
for i, class_name in enumerate(CLASS_NAMES):
    support = np.sum(y_true == i)
    print(f"{class_name.capitalize():<15} {precision[i]*100:>10.2f}%  {recall[i]*100:>10.2f}%  {f1[i]*100:>10.2f}%  {support:>10}")

print("\n" + "="*70)
print("DETAILED CLASSIFICATION REPORT")
print("="*70)
print(classification_report(y_true, y_pred, target_names=[c.capitalize() for c in CLASS_NAMES]))

print("\n" + "="*70)
print("CONFUSION MATRIX")
print("="*70)
print(f"{'':<15} {'Predicted:':<30}")
print(f"{'Actual':<15} ", end="")
for name in CLASS_NAMES:
    print(f"{name.capitalize():<10}", end="")
print()
print("-"*50)
for i, name in enumerate(CLASS_NAMES):
    print(f"{name.capitalize():<15} ", end="")
    for j in range(len(CLASS_NAMES)):
        print(f"{cm[i][j]:<10}", end="")
    print()

# Create visualization
print(f"\n[INFO] Creating visualization...")
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. Confusion Matrix
ax1 = fig.add_subplot(gs[0, 0])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=[c.capitalize() for c in CLASS_NAMES],
            yticklabels=[c.capitalize() for c in CLASS_NAMES],
            cbar_kws={'label': 'Count'})
ax1.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
ax1.set_xlabel('Predicted Label', fontsize=12)
ax1.set_ylabel('True Label', fontsize=12)

# 2. Per-Class Metrics Bar Chart
ax2 = fig.add_subplot(gs[0, 1])
x = np.arange(len(CLASS_NAMES))
width = 0.25
bars1 = ax2.bar(x - width, precision, width, label='Precision', alpha=0.8, color='#FF6B6B')
bars2 = ax2.bar(x, recall, width, label='Recall', alpha=0.8, color='#4ECDC4')
bars3 = ax2.bar(x + width, f1, width, label='F1-Score', alpha=0.8, color='#95E1D3')
ax2.set_xlabel('Tumor Class', fontsize=12)
ax2.set_ylabel('Score', fontsize=12)
ax2.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels([c.capitalize() for c in CLASS_NAMES])
ax2.legend(fontsize=11)
ax2.set_ylim([0, 1.1])
ax2.grid(axis='y', alpha=0.3)

# 3. Overall Metrics Summary
ax3 = fig.add_subplot(gs[0, 2])
ax3.axis('off')
metrics_text = f"""
OVERALL PERFORMANCE METRICS

Accuracy: {accuracy*100:.2f}%

Macro Averages:
  Precision: {macro_precision*100:.2f}%
  Recall: {macro_recall*100:.2f}%
  F1-Score: {macro_f1*100:.2f}%

Weighted Averages:
  Precision: {weighted_precision*100:.2f}%
  Recall: {weighted_recall*100:.2f}%
  F1-Score: {weighted_f1*100:.2f}%
"""
ax3.text(0.1, 0.5, metrics_text, fontsize=12, family='monospace',
         verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 4. Training History (if available)
if history:
    ax4 = fig.add_subplot(gs[1, :2])
    if 'accuracy' in history and 'val_accuracy' in history:
        epochs = range(1, len(history['accuracy']) + 1)
        ax4.plot(epochs, history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
        ax4.plot(epochs, history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('Accuracy', fontsize=12)
        ax4.set_title('Training History - Accuracy', fontsize=14, fontweight='bold')
        ax4.legend(fontsize=11)
        ax4.grid(alpha=0.3)
    
    ax5 = fig.add_subplot(gs[1, 2])
    if 'loss' in history and 'val_loss' in history:
        epochs = range(1, len(history['loss']) + 1)
        ax5.plot(epochs, history['loss'], 'b-', label='Training Loss', linewidth=2)
        ax5.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        ax5.set_xlabel('Epoch', fontsize=12)
        ax5.set_ylabel('Loss', fontsize=12)
        ax5.set_title('Training History - Loss', fontsize=14, fontweight='bold')
        ax5.legend(fontsize=11)
        ax5.grid(alpha=0.3)

# 5. ROC Curves (if binary classification, show for each class)
ax6 = fig.add_subplot(gs[2, :])
# Binarize the output for ROC
y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
n_classes = 3

colors = ['#FF6B6B', '#4ECDC4', '#95E1D3']
for i, color in zip(range(n_classes), colors):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
    roc_auc = auc(fpr, tpr)
    ax6.plot(fpr, tpr, color=color, lw=2,
             label=f'{CLASS_NAMES[i].capitalize()} (AUC = {roc_auc:.3f})')

ax6.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
ax6.set_xlim([0.0, 1.0])
ax6.set_ylim([0.0, 1.05])
ax6.set_xlabel('False Positive Rate', fontsize=12)
ax6.set_ylabel('True Positive Rate', fontsize=12)
ax6.set_title('ROC Curves for Each Class', fontsize=14, fontweight='bold')
ax6.legend(loc="lower right", fontsize=11)
ax6.grid(alpha=0.3)

plt.suptitle(f'Brain Tumor Detection - Ensemble Model ({len(models)} models) - Complete Performance Metrics', 
             fontsize=16, fontweight='bold', y=0.995)

# Save figure
output_path = os.path.join(BASE_DIR, "research_figures", "Model_Performance_Metrics.png")
os.makedirs(os.path.dirname(output_path), exist_ok=True)
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"[SUCCESS] Visualization saved to: {output_path}")

print("\n" + "="*70)
print("ENSEMBLE EVALUATION COMPLETE!")
print("="*70)
print(f"\nEnsemble Accuracy ({len(models)} models combined): {accuracy*100:.2f}%")
print(f"All metrics have been calculated and saved to visualization.")
print(f"\nTo view the visualization, open: {output_path}")
print(f"\n[NOTE] This is the ensemble accuracy combining {len(models)} models.")
print(f"       Individual model accuracies may vary, but ensemble improves performance!")

