

import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "processed_dataset")
MODEL_PATH = os.path.join(BASE_DIR, "baseline_brain_tumor_cnn.h5")
FIGURES_DIR = os.path.join(BASE_DIR, "research_figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

CLASS_NAMES = ["glioma", "meningioma", "pituitary"]
IMG_SIZE = 224

# ============================================================================
# FIGURE 2: Example MRI Slices from Different Classes
# ============================================================================
def generate_figure2():
    """Generate Figure 2: Example MRI slices from different tumor classes"""
    print("[INFO] Generating Figure 2: Example MRI Slices...")
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # Get one sample from each class
    classes = ["glioma", "meningioma", "pituitary"]
    titles = ["(a) Glioma tumor MRI", "(b) Meningioma tumor MRI", 
              "(c) Pituitary tumor MRI", "(d) Normal brain MRI"]
    
    for idx, class_name in enumerate(classes):
        class_dir = os.path.join(DATASET_DIR, class_name)
        if os.path.exists(class_dir):
            files = [f for f in os.listdir(class_dir) if f.endswith('.png')]
            if files:
                img_path = os.path.join(class_dir, files[0])
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                axes[idx].imshow(img, cmap='gray')
                axes[idx].set_title(titles[idx], fontsize=12, fontweight='bold')
                axes[idx].axis('off')
    
    # For normal brain, we don't have it in dataset, so use a sample
    # You can add a normal brain image if available
    axes[3].text(0.5, 0.5, 'Normal Brain\n(Not in dataset)', 
                 ha='center', va='center', fontsize=12)
    axes[3].set_title(titles[3], fontsize=12, fontweight='bold')
    axes[3].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "Figure2_MRI_Samples.png"), dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Figure 2 saved to {FIGURES_DIR}/Figure2_MRI_Samples.png")
    plt.close()

# ============================================================================
# FIGURE 3 & 7: Training Curves (Accuracy and Loss)
# ============================================================================
def generate_figure3_and_7(history):
    """Generate Figure 3: Training/Validation Accuracy and Figure 7: Loss curves"""
    print("[INFO] Generating Figure 3 & 7: Training Curves...")
    
    if history is None:
        print("[WARNING] No training history available. Train model first!")
        return
    
    epochs = range(1, len(history.history['accuracy']) + 1)
    
    # Figure 3: Accuracy Curves
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    plt.plot(epochs, history.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    plt.title('Training and Validation Accuracy Over Epochs', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "Figure3_Accuracy_Curves.png"), dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Figure 3 saved to {FIGURES_DIR}/Figure3_Accuracy_Curves.png")
    plt.close()
    
    # Figure 7: Loss Curves
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history.history['loss'], 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    plt.title('Training and Validation Loss Over Epochs', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "Figure7_Loss_Curves.png"), dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Figure 7 saved to {FIGURES_DIR}/Figure7_Loss_Curves.png")
    plt.close()

# ============================================================================
# FIGURE 9: Class Distribution
# ============================================================================
def generate_figure9():
    """Generate Figure 9: Class Distribution Visualization"""
    print("[INFO] Generating Figure 9: Class Distribution...")
    
    class_counts = {}
    for class_name in CLASS_NAMES:
        class_dir = os.path.join(DATASET_DIR, class_name)
        if os.path.exists(class_dir):
            count = len([f for f in os.listdir(class_dir) if f.endswith('.png')])
            class_counts[class_name.capitalize()] = count
    
    # Bar chart
    plt.figure(figsize=(10, 6))
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    colors = ['#FF6B6B', '#4ECDC4', '#95E1D3']
    
    bars = plt.bar(classes, counts, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    plt.title('Class Distribution in Dataset', fontsize=14, fontweight='bold')
    plt.xlabel('Tumor Class', fontsize=12)
    plt.ylabel('Number of Images', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                str(count), ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "Figure9_Class_Distribution.png"), dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Figure 9 saved to {FIGURES_DIR}/Figure9_Class_Distribution.png")
    plt.close()

# ============================================================================
# FIGURE 10: Preprocessing Comparison
# ============================================================================
def generate_figure10():
    """Generate Figure 10: Preprocessing Comparison"""
    print("[INFO] Generating Figure 10: Preprocessing Comparison...")
    
    # Load a raw .mat file
    import h5py
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    mat_file_path = os.path.join(BASE_DIR, "1512427", "brainTumorDataPublic_1-766")
    
    if os.path.exists(mat_file_path):
        mat_files = [f for f in os.listdir(mat_file_path) if f.endswith('.mat')]
        if mat_files:
            with h5py.File(os.path.join(mat_file_path, mat_files[0]), 'r') as f:
                cjdata = f["cjdata"]
                raw_image = np.array(cjdata["image"]).T
            
            # After preprocessing (normalized)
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
            print(f"[SUCCESS] Figure 10 saved to {FIGURES_DIR}/Figure10_Preprocessing_Comparison.png")
            plt.close()
        else:
            print("[WARNING] No .mat files found for preprocessing comparison")
    else:
        print("[WARNING] Dataset folder not found for preprocessing comparison")

# ============================================================================
# FIGURE 12: Confusion Matrix and ROC Curves
# ============================================================================
def generate_figure12(model, test_data):
    """Generate Figure 12: Confusion Matrix and ROC Curves"""
    print("[INFO] Generating Figure 12: Confusion Matrix and ROC Curves...")
    
    if model is None or test_data is None:
        print("[WARNING] Model or test data not available. Run evaluation first!")
        return
    
    # Get predictions
    y_true = []
    y_pred = []
    y_pred_proba = []
    
    for i in range(len(test_data)):
        batch_x, batch_y = test_data[i]
        pred_proba = model.predict(batch_x, verbose=0)
        pred = np.argmax(pred_proba, axis=1)
        true = np.argmax(batch_y, axis=1)
        
        y_true.extend(true)
        y_pred.extend(pred)
        y_pred_proba.extend(pred_proba)
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_pred_proba = np.array(y_pred_proba)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # (a) Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    axes[0].set_title('(a) Confusion Matrix', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Predicted Label', fontsize=11)
    axes[0].set_ylabel('True Label', fontsize=11)
    
    # (b) ROC Curves
    y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
    n_classes = 3
    
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        axes[1].plot(fpr, tpr, linewidth=2, 
                    label=f'{CLASS_NAMES[i].capitalize()} (AUC = {roc_auc:.2f})')
    
    axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    axes[1].set_xlabel('False Positive Rate', fontsize=11)
    axes[1].set_ylabel('True Positive Rate', fontsize=11)
    axes[1].set_title('(b) ROC Curves', fontsize=12, fontweight='bold')
    axes[1].legend(loc='lower right', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "Figure12_Confusion_Matrix_ROC.png"), dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Figure 12 saved to {FIGURES_DIR}/Figure12_Confusion_Matrix_ROC.png")
    plt.close()
    
    # Print classification report
    print("\n[INFO] Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

# ============================================================================
# FIGURE 11: Performance Metrics Bar Chart
# ============================================================================
def generate_figure11(model, test_data):
    """Generate Figure 11: Performance Metrics Bar Chart"""
    print("[INFO] Generating Figure 11: Performance Metrics...")
    
    if model is None or test_data is None:
        print("[WARNING] Model or test data not available!")
        return
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    y_true = []
    y_pred = []
    
    for i in range(len(test_data)):
        batch_x, batch_y = test_data[i]
        pred = model.predict(batch_x, verbose=0)
        pred = np.argmax(pred, axis=1)
        true = np.argmax(batch_y, axis=1)
        y_true.extend(true)
        y_pred.extend(pred)
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Calculate metrics per class
    precision = precision_score(y_true, y_pred, average=None)
    recall = recall_score(y_true, y_pred, average=None)
    f1 = f1_score(y_true, y_pred, average=None)
    accuracy = accuracy_score(y_true, y_pred)
    
    # Overall metrics
    overall_precision = precision_score(y_true, y_pred, average='macro')
    overall_recall = recall_score(y_true, y_pred, average='macro')
    overall_f1 = f1_score(y_true, y_pred, average='macro')
    
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
    bars2 = ax.bar(x, recall, width, label='Recall', alpha=0.8)
    bars3 = ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)
    
    ax.set_xlabel('Tumor Class', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Performance Metrics by Class', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in CLASS_NAMES])
    ax.legend(fontsize=11)
    ax.set_ylim([0, 1.1])
    ax.grid(axis='y', alpha=0.3)
    
    # Add overall accuracy text
    ax.text(0.02, 0.98, f'Overall Accuracy: {accuracy:.3f}', 
            transform=ax.transAxes, fontsize=11, fontweight='bold',
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "Figure11_Performance_Metrics.png"), dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Figure 11 saved to {FIGURES_DIR}/Figure11_Performance_Metrics.png")
    plt.close()

if __name__ == "__main__":
    print("=" * 60)
    print("Research Paper Figure Generator")
    print("=" * 60)
    
    # Generate figures that don't require trained model
    generate_figure2()
    generate_figure9()
    generate_figure10()
    
    print("\n[INFO] To generate Figures 3, 7, 11, and 12, you need to:")
    print("1. Train the model first using train_cnn.py")
    print("2. Then run this script with model and history loaded")
    print("\n[INFO] Basic figures (2, 9, 10) have been generated!")

