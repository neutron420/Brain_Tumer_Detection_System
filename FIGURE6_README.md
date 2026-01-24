# Figure 6: Hierarchical Feature Maps

## Description

Figure 6 shows **Hierarchical Feature Maps Extracted by Different CNN Layers**. This visualization demonstrates how the CNN extracts features at different levels of abstraction:

- **Early Layers**: Extract low-level features (edges, textures, basic patterns)
- **Intermediate Layers**: Extract mid-level features (shapes, regions, combinations)
- **Deep Layers**: Extract high-level features (tumor patterns, complex structures)

## How to Generate

### Run the Script:

```bash
cd Brain_Tumer_Detection_System
python generate_figure6_feature_maps.py
```

## What It Shows

1. **Input MRI Image**: Original brain scan
2. **Early Layer Feature Maps**: Shows how the first convolutional layer detects basic features like edges and textures
3. **Intermediate Layer Feature Maps**: Shows mid-level feature extraction
4. **Deep Layer Feature Maps**: Shows high-level feature extraction that identifies tumor patterns

## Output Files

The script generates two files:

1. **`Figure6_Hierarchical_Feature_Maps.png`**: Main figure showing hierarchical progression
2. **`Figure6_Detailed_Feature_Maps.png`**: Detailed comparison of early vs deep layers with more filters

## Technical Details

- Extracts feature maps from all convolutional layers in the CNN
- Visualizes representative filters from each layer
- Shows the progression from low-level to high-level features
- Uses color maps to highlight different feature activations

## Requirements

- Trained model file (ensemble_model_1_final.h5 or similar)
- Sample image from processed_dataset
- TensorFlow, OpenCV, NumPy, Matplotlib

## Note

This Figure 6 is different from the data augmentation Figure 6. This one focuses on CNN internal feature extraction, which is important for understanding how the model processes images.

