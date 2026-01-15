# Brain Tumor Detection System - Type & Stage Detection Guide

## Overview

This system can detect:
1. **Tumor Type**: Glioma, Meningioma, or Pituitary
2. **Tumor Stage**: Early Stage, Intermediate Stage, or Advanced Stage

## How to Use

### Method 1: Command Line (Recommended)

```bash
cd Brain_Tumer_Detection_System
python detect_tumor_type_and_stage.py <image_path>
```

**Example:**
```bash
python detect_tumor_type_and_stage.py test_image.png
python detect_tumor_type_and_stage.py processed_dataset/glioma/image1.png
```

### Method 2: Simple Test Script

```bash
python test_tumor_detection.py <image_path>
```

### Method 3: Python Code

```python
from detect_tumor_type_and_stage import predict_tumor

# Detect tumor type and stage
results = predict_tumor("path/to/brain_scan.png", show_visualization=True)

# Access results
print(f"Tumor Type: {results['tumor_type']}")
print(f"Tumor Type Confidence: {results['tumor_type_confidence']:.2f}%")
print(f"Tumor Stage: {results['tumor_stage']}")
print(f"Tumor Stage Confidence: {results['tumor_stage_confidence']:.2f}%")
```

## Output

The system will:
1. **Display** a comprehensive visualization showing:
   - Original MRI scan
   - Grad-CAM heatmap (showing tumor regions)
   - Overlay visualization
   - Detection results panel with:
     - Tumor Type (Glioma/Meningioma/Pituitary)
     - Tumor Stage (Early/Intermediate/Advanced)
     - Class probabilities
     - Stage analysis details

2. **Save** the visualization to `detection_results/` folder

3. **Print** detection summary in console

## Tumor Stage Detection Method

The stage detection uses multiple image analysis techniques:

1. **Tumor Size Analysis**: Calculates tumor area as percentage of image
2. **Intensity Analysis**: Measures mean intensity and variance
3. **Shape Analysis**: Calculates circularity (regularity of tumor shape)
4. **Edge Complexity**: Analyzes tumor boundary characteristics
5. **Confidence Factor**: Uses prediction confidence as additional indicator

### Stage Classification:
- **Early Stage**: Small tumor, well-defined boundaries, lower intensity
- **Intermediate Stage**: Medium size, moderate complexity
- **Advanced Stage**: Large tumor, irregular boundaries, high intensity variance

## Requirements

- Trained model file (ensemble_model_1_final.h5 or similar)
- Python packages: tensorflow, opencv-python, numpy, matplotlib

## Example Output

```
======================================================================
Brain Tumor Detection System - Type & Stage Detection
======================================================================

[INFO] Loading model: ensemble_model_1_final.h5
[SUCCESS] Model loaded!

[INFO] Loading image: test_image.png
[SUCCESS] Image loaded and preprocessed!

[INFO] Analyzing tumor type...
[SUCCESS] Tumor Type Detected: GLIOMA
[INFO] Confidence: 94.23%

[INFO] Analyzing tumor stage...
[SUCCESS] Tumor Stage: Intermediate Stage
[INFO] Stage Confidence: 87.45%
[INFO] Tumor Area: 8.32% of image

======================================================================
DETECTION SUMMARY
======================================================================
Tumor Type: GLIOMA (94.23% confidence)
Tumor Stage: Intermediate Stage (87.45% confidence)
Tumor Area: 8.32% of image
======================================================================
```

## Notes

- The stage detection is based on image analysis heuristics
- For clinical use, always consult with medical professionals
- The system is designed as a decision-support tool, not a replacement for medical diagnosis

