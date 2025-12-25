# Required Figures and Images for Research Paper

Based on your research paper, here are all the figures and images you need to generate:

## 📊 **Figure 1: Overall System Architecture**
- **Description**: Shows the integration of CNN with Grad-CAM for explainable brain tumor classification
- **Content**: 
  - Input MRI → Preprocessing → CNN Classification → Grad-CAM Explainability → Visualization
  - Should show the complete workflow diagram

## 🧠 **Figure 2: Example MRI Slices**
- **Description**: Example MRI slices from different tumor classes and normal brain tissue
- **Content**: Four sub-images showing:
  - (a) Glioma tumor MRI slice showing irregular boundaries
  - (b) Meningioma tumor MRI slice showing well-defined margins
  - (c) Pituitary tumor MRI slice showing sellar region involvement
  - (d) Normal brain MRI for comparison
- **How to Generate**: Use your `explore_dataset.py` script to extract sample images from each class

## 📈 **Figure 3: Training and Validation Accuracy Curves**
- **Description**: Training and validation accuracy over epochs showing model convergence
- **Content**: Line graph with:
  - X-axis: Epochs
  - Y-axis: Accuracy (0-1 or 0-100%)
  - Two lines: Training accuracy and Validation accuracy
- **How to Generate**: Modify `train_cnn.py` to save and plot the training history

## 🎨 **Figure 4: Grad-CAM Pipeline Visualization**
- **Description**: Shows the Grad-CAM visualization process
- **Content**: Three sub-images:
  - (a) Original MRI
  - (b) Heatmap (Grad-CAM output)
  - (c) Overlay (heatmap overlaid on original image)
- **How to Generate**: Use `test_single_image_gradcam_TRUE_FINAL.py` or `grad_cam_FINAL_WORKING.py`

## 📉 **Figure 7: Training and Validation Loss Curves**
- **Description**: Training and validation loss over epochs
- **Content**: Line graph with:
  - X-axis: Epochs
  - Y-axis: Loss
  - Two lines: Training loss and Validation loss
- **How to Generate**: Modify `train_cnn.py` to save and plot the loss history

## 🔄 **Figure 8: Step-by-Step Workflow**
- **Description**: Complete workflow from MRI input to explainable output
- **Content**: Flowchart showing:
  - MRI Input → Preprocessing → CNN Feature Extraction → Classification → Grad-CAM → Visualization & Report
- **How to Generate**: Create a flowchart diagram

## 📊 **Figure 9: Class Distribution Visualization**
- **Description**: Class distribution showing the proportion of each tumor type
- **Content**: Bar chart or pie chart showing:
  - Glioma: 1426 images (or 1420 as per paper)
  - Meningioma: 708 images (or 1128 as per paper)
  - Pituitary: 930 images (or 516 as per paper)
- **How to Generate**: Create a script to count images in each class and plot

## 🖼️ **Figure 10: Preprocessing Comparison**
- **Description**: Comparison of MRI images before and after preprocessing
- **Content**: Two sub-images:
  - (a) Original MRI before preprocessing
  - (b) MRI after preprocessing and normalization
- **How to Generate**: Load a raw .mat file and show before/after normalization

## 📊 **Figure 11: Performance Metrics Bar Chart**
- **Description**: Bar chart showing performance metrics (Accuracy, Precision, Recall, F1-Score)
- **Content**: Bar chart with metrics for each class and overall
- **How to Generate**: Calculate metrics after training and create visualization

## 📊 **Figure 12: Confusion Matrix and ROC Curves**
- **Description**: Classification performance visualization
- **Content**: Two sub-figures:
  - (a) Confusion matrix (3x3 matrix for 3 classes)
  - (b) ROC curves per class (3 curves)
- **How to Generate**: 
  - Confusion Matrix: Use sklearn.metrics.confusion_matrix
  - ROC Curves: Use sklearn.metrics.roc_curve for each class

## 💻 **Figure 13: Clinical Deployment Interface**
- **Description**: Screenshot or mockup of the clinical deployment interface
- **Content**: UI showing:
  - Image upload
  - Prediction results
  - Grad-CAM visualization
  - Confidence scores
- **How to Generate**: Create a simple web interface or mockup

---

## 🛠️ **Scripts to Create/Modify:**

1. **For Figure 2 (Sample Images)**: Enhance `explore_dataset.py`
2. **For Figure 3 & 7 (Training Curves)**: Modify `train_cnn.py` to save history
3. **For Figure 4 (Grad-CAM)**: Already have scripts - use them!
4. **For Figure 9 (Class Distribution)**: Create new script
5. **For Figure 10 (Preprocessing)**: Create new script
6. **For Figure 11 & 12 (Metrics)**: Create evaluation script

Would you like me to create scripts to generate these figures?

