"""
Complete script to generate all research paper figures
Run this AFTER training the model
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "processed_dataset")
MODEL_PATH = os.path.join(BASE_DIR, "baseline_brain_tumor_cnn.h5")
HISTORY_PATH = os.path.join(BASE_DIR, "training_history.pkl")
FIGURES_DIR = os.path.join(BASE_DIR, "research_figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

CLASS_NAMES = ["glioma", "meningioma", "pituitary"]
IMG_SIZE = 224
BATCH_SIZE = 16

print("=" * 70)
print("Research Paper Figure Generator - Complete Version")
print("=" * 70)

# ============================================================================
# Load Model and History
# ============================================================================
print("\n[INFO] Loading trained model...")
if not os.path.exists(MODEL_PATH):
    print(f"[ERROR] Model not found at {MODEL_PATH}")
    print("[INFO] Please train the model first using train_cnn.py")
    exit(1)

model = tf.keras.models.load_model(MODEL_PATH)
print("[SUCCESS] Model loaded!")

# Load training history
history_dict = None
if os.path.exists(HISTORY_PATH):
    with open(HISTORY_PATH, "rb") as f:
        history_dict = pickle.load(f)
    print("[SUCCESS] Training history loaded!")
else:
    print("[WARNING] Training history not found. Some figures cannot be generated.")

# ============================================================================
# Prepare Test Data
# ============================================================================
print("\n[INFO] Preparing test data...")
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
test_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)
print("[SUCCESS] Test data prepared!")

# ============================================================================
# FIGURE 2: Example MRI Slices
# ============================================================================
print("\n[INFO] Generating Figure 2: Example MRI Slices...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

classes = ["glioma", "meningioma", "pituitary"]
titles = ["(a) Glioma tumor MRI\nshowing irregular boundaries", 
          "(b) Meningioma tumor MRI\nshowing well-defined margins",
          "(c) Pituitary tumor MRI\nshowing sellar region involvement"]

for idx, class_name in enumerate(classes):
    class_dir = os.path.join(DATASET_DIR, class_name)
    if os.path.exists(class_dir):
        files = [f for f in os.listdir(class_dir) if f.endswith('.png')]
        if files:
            img_path = os.path.join(class_dir, files[0])
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(titles[idx], fontsize=11, fontweight='bold')
            axes[idx].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "Figure2_MRI_Samples.png"), dpi=300, bbox_inches='tight')
print(f"[SUCCESS] Figure 2 saved!")

# ============================================================================
# FIGURE 3: Training/Validation Accuracy
# ============================================================================
if history_dict:
    print("\n[INFO] Generating Figure 3: Accuracy Curves...")
    epochs = range(1, len(history_dict['accuracy']) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history_dict['accuracy'], 'b-', label='Training Accuracy', linewidth=2, marker='o', markersize=4)
    plt.plot(epochs, history_dict['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2, marker='s', markersize=4)
    plt.title('Training and Validation Accuracy Over Epochs', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(fontsize=11, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "Figure3_Accuracy_Curves.png"), dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Figure 3 saved!")

# ============================================================================
# FIGURE 7: Training/Validation Loss
# ============================================================================
if history_dict:
    print("\n[INFO] Generating Figure 7: Loss Curves...")
    epochs = range(1, len(history_dict['loss']) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history_dict['loss'], 'b-', label='Training Loss', linewidth=2, marker='o', markersize=4)
    plt.plot(epochs, history_dict['val_loss'], 'r-', label='Validation Loss', linewidth=2, marker='s', markersize=4)
    plt.title('Training and Validation Loss Over Epochs', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=11, loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "Figure7_Loss_Curves.png"), dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Figure 7 saved!")

# ============================================================================
# FIGURE 9: Class Distribution
# ============================================================================
print("\n[INFO] Generating Figure 9: Class Distribution...")
class_counts = {}
for class_name in CLASS_NAMES:
    class_dir = os.path.join(DATASET_DIR, class_name)
    if os.path.exists(class_dir):
        count = len([f for f in os.listdir(class_dir) if f.endswith('.png')])
        class_counts[class_name.capitalize()] = count

plt.figure(figsize=(10, 6))
classes = list(class_counts.keys())
counts = list(class_counts.values())
colors = ['#FF6B6B', '#4ECDC4', '#95E1D3']

bars = plt.bar(classes, counts, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
plt.title('Class Distribution in Dataset', fontsize=14, fontweight='bold')
plt.xlabel('Tumor Class', fontsize=12)
plt.ylabel('Number of Images', fontsize=12)
plt.grid(axis='y', alpha=0.3)

for bar, count in zip(bars, counts):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            str(count), ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "Figure9_Class_Distribution.png"), dpi=300, bbox_inches='tight')
print(f"[SUCCESS] Figure 9 saved!")

# ============================================================================
# FIGURE 10: Preprocessing Comparison
# ============================================================================
print("\n[INFO] Generating Figure 10: Preprocessing Comparison...")
import h5py
mat_file_path = os.path.join(BASE_DIR, "1512427", "brainTumorDataPublic_1-766")

if os.path.exists(mat_file_path):
    mat_files = [f for f in os.listdir(mat_file_path) if f.endswith('.mat')]
    if mat_files:
        with h5py.File(os.path.join(mat_file_path, mat_files[0]), 'r') as f:
            cjdata = f["cjdata"]
            raw_image = np.array(cjdata["image"]).T
        
        processed_image = cv2.normalize(raw_image, None, 0, 255, cv2.NORM_MINMAX)
        processed_image = processed_image.astype("uint8")
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        axes[0].imshow(raw_image, cmap='gray')
        axes[0].set_title('(a) Original MRI before preprocessing', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(processed_image, cmap='gray')
        axes[1].set_title('(b) MRI after preprocessing and normalization', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "Figure10_Preprocessing_Comparison.png"), dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Figure 10 saved!")

# ============================================================================
# FIGURE 11: Performance Metrics
# ============================================================================
print("\n[INFO] Generating Figure 11: Performance Metrics...")
y_true = []
y_pred = []

print("[INFO] Computing predictions (this may take a while)...")
for i in range(len(test_data)):
    batch_x, batch_y = test_data[i]
    pred = model.predict(batch_x, verbose=0)
    pred = np.argmax(pred, axis=1)
    true = np.argmax(batch_y, axis=1)
    y_true.extend(true)
    y_pred.extend(pred)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

precision = precision_score(y_true, y_pred, average=None)
recall = recall_score(y_true, y_pred, average=None)
f1 = f1_score(y_true, y_pred, average=None)
accuracy = accuracy_score(y_true, y_pred)

x = np.arange(len(CLASS_NAMES))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width, precision, width, label='Precision', alpha=0.8, color='#FF6B6B')
bars2 = ax.bar(x, recall, width, label='Recall', alpha=0.8, color='#4ECDC4')
bars3 = ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8, color='#95E1D3')

ax.set_xlabel('Tumor Class', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Performance Metrics by Class', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([c.capitalize() for c in CLASS_NAMES])
ax.legend(fontsize=11)
ax.set_ylim([0, 1.1])
ax.grid(axis='y', alpha=0.3)

ax.text(0.02, 0.98, f'Overall Accuracy: {accuracy:.3f}', 
        transform=ax.transAxes, fontsize=11, fontweight='bold',
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "Figure11_Performance_Metrics.png"), dpi=300, bbox_inches='tight')
print(f"[SUCCESS] Figure 11 saved!")

# ============================================================================
# FIGURE 12: Confusion Matrix and ROC Curves
# ============================================================================
print("\n[INFO] Generating Figure 12: Confusion Matrix and ROC Curves...")
y_pred_proba = []

# Reset test data generator
test_data.reset()
for i in range(len(test_data)):
    batch_x, _ = test_data[i]
    pred_proba = model.predict(batch_x, verbose=0)
    y_pred_proba.extend(pred_proba)

y_pred_proba = np.array(y_pred_proba)
cm = confusion_matrix(y_true, y_pred)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=[c.capitalize() for c in CLASS_NAMES], 
            yticklabels=[c.capitalize() for c in CLASS_NAMES],
            cbar_kws={'label': 'Count'})
axes[0].set_title('(a) Confusion Matrix', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Predicted Label', fontsize=11)
axes[0].set_ylabel('True Label', fontsize=11)

# ROC Curves
y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
n_classes = 3

for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, linewidth=2, 
                label=f'{CLASS_NAMES[i].capitalize()} (AUC = {roc_auc:.3f})')

axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
axes[1].set_xlabel('False Positive Rate', fontsize=11)
axes[1].set_ylabel('True Positive Rate', fontsize=11)
axes[1].set_title('(b) ROC Curves', fontsize=12, fontweight='bold')
axes[1].legend(loc='lower right', fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "Figure12_Confusion_Matrix_ROC.png"), dpi=300, bbox_inches='tight')
print(f"[SUCCESS] Figure 12 saved!")

# Print classification report
print("\n" + "=" * 70)
print("Classification Report:")
print("=" * 70)
print(classification_report(y_true, y_pred, target_names=[c.capitalize() for c in CLASS_NAMES]))

print("\n" + "=" * 70)
print("[SUCCESS] All figures generated successfully!")
print(f"[INFO] Figures saved in: {FIGURES_DIR}")
print("=" * 70)

