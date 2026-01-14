"""
Generate Figure 6: Hierarchical Feature Maps Extracted by Different CNN Layers
This shows how the CNN extracts features at different levels of abstraction
"""

import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "processed_dataset")
FIGURES_DIR = os.path.join(BASE_DIR, "research_figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

CLASS_NAMES = ["glioma", "meningioma", "pituitary"]
IMG_SIZE = 224

# Find model
MODEL_PATH = None
possible_models = [
    os.path.join(BASE_DIR, "ensemble_model_1_final.h5"),
    os.path.join(BASE_DIR, "ensemble_model_1.h5"),
    os.path.join(BASE_DIR, "baseline_brain_tumor_cnn.h5")
]
for model_path in possible_models:
    if os.path.exists(model_path):
        MODEL_PATH = model_path
        break

print("=" * 70)
print("Generating Figure 6: Hierarchical Feature Maps from CNN Layers")
print("=" * 70)

if MODEL_PATH is None:
    print("[ERROR] Model not found!")
    exit(1)

print(f"[INFO] Using model: {os.path.basename(MODEL_PATH)}")

# Load model
model = tf.keras.models.load_model(MODEL_PATH)
print("[SUCCESS] Model loaded!")

# Get a sample image
sample_img_path = None
for class_name in CLASS_NAMES:
    class_dir = os.path.join(DATASET_DIR, class_name)
    if os.path.exists(class_dir):
        files = [f for f in os.listdir(class_dir) if f.endswith('.png')]
        if files:
            sample_img_path = os.path.join(class_dir, files[0])
            break

if sample_img_path is None:
    print("[ERROR] No sample image found!")
    exit(1)

print(f"[INFO] Using sample image: {os.path.basename(sample_img_path)}")

# Load and preprocess image
img = cv2.imread(sample_img_path, cv2.IMREAD_GRAYSCALE)
img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img_normalized = img_resized.astype('float32') / 255.0
img_array = np.expand_dims(img_normalized, axis=(0, -1))

# Find all convolutional layers
conv_layers = []
layer_names = []
for i, layer in enumerate(model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        conv_layers.append(i)
        layer_names.append(layer.name if hasattr(layer, 'name') else f'Conv2D_{i}')

print(f"\n[INFO] Found {len(conv_layers)} convolutional layers")

# Create models to extract feature maps from each layer
feature_models = []
print("\n[INFO] Building feature extraction models...")

for layer_idx in conv_layers:
    # Build intermediate model up to this convolutional layer
    intermediate_input = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x = intermediate_input
    
    # Process layers up to and including the target conv layer
    for i in range(layer_idx + 1):
        layer = model.layers[i]
        
        # Handle different layer types
        if isinstance(layer, tf.keras.layers.Conv2D):
            x = layer(x)
        elif isinstance(layer, tf.keras.layers.BatchNormalization):
            x = layer(x)
        elif isinstance(layer, tf.keras.layers.MaxPooling2D):
            x = layer(x)
        elif isinstance(layer, tf.keras.layers.Dropout):
            x = layer(x, training=False)  # Set training=False for inference
        elif isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
            # Stop before global pooling (we want spatial features)
            break
        elif isinstance(layer, tf.keras.layers.Flatten):
            # Stop before flattening (we want spatial features)
            break
        elif isinstance(layer, tf.keras.layers.Dense):
            # Stop before dense layers (we want spatial features)
            break
    
    # Create model that outputs feature maps from this layer
    feature_model = tf.keras.Model(inputs=intermediate_input, outputs=x)
    feature_models.append(feature_model)
    print(f"[INFO] Created feature model for layer {layer_idx}: {model.layers[layer_idx].name}")

# Get feature maps from each layer
print("\n[INFO] Extracting feature maps...")
all_feature_maps = []
for i, feature_model in enumerate(feature_models):
    feature_maps = feature_model.predict(img_array, verbose=0)
    all_feature_maps.append(feature_maps[0])  # Remove batch dimension
    print(f"[INFO] Layer {i+1}: Feature map shape {feature_maps[0].shape}")

# Select 3 layers: First, Middle, and Last
num_layers = len(all_feature_maps)
if num_layers >= 3:
    selected_indices = [0, num_layers // 2, num_layers - 1]
    layer_labels = ["Layer 1", "Layer 2", "Layer 3"]
else:
    selected_indices = list(range(num_layers))
    layer_labels = [f"Layer {i+1}" for i in range(num_layers)]

selected_feature_maps = [all_feature_maps[i] for i in selected_indices]
selected_layer_names = [layer_names[i] for i in selected_indices]

print(f"\n[INFO] Generating 3 separate images:")
print(f"  1. Layer 1 (First Layer)")
print(f"  2. Layer 2 (Middle Layer)")
print(f"  3. Layer 3 (Final Layer)")

output_files = [
    "Figure6_Layer1_FirstLayer.png",
    "Figure6_Layer2_MiddleLayer.png",
    "Figure6_Layer3_FinalLayer.png"
]

for img_idx, (layer_idx, feature_map, layer_name, layer_label) in enumerate(
    zip(selected_indices, selected_feature_maps, selected_layer_names, layer_labels)
):
    # Create separate figure for each layer with better spacing
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor('#FFFFFF')
    
    # Create grid layout with more space for titles
    gs = fig.add_gridspec(3, 1, hspace=0.4, left=0.05, right=0.95, top=0.92, bottom=0.08, height_ratios=[0.15, 0.35, 0.5])
    
    # Main title at top
    ax_title = fig.add_subplot(gs[0, 0])
    ax_title.axis('off')
    title_text = f'Figure 6: Feature Maps - {layer_label}'
    ax_title.text(0.5, 0.5, title_text, ha='center', va='center', 
                 fontsize=22, fontweight='bold', color='#2C3E50', transform=ax_title.transAxes)
    
    # Original image in middle
    ax0 = fig.add_subplot(gs[1, 0])
    ax0.imshow(img_resized, cmap='gray')
    ax0.set_title('Input MRI Image', fontsize=16, fontweight='bold', pad=20, color='#2C3E50')
    ax0.axis('off')
    
    # Feature maps at bottom
    ax = fig.add_subplot(gs[2, 0])
    
    # Get shape
    h, w, num_filters = feature_map.shape
    
    # Select 16 representative filters to visualize
    num_filters_to_show = min(16, num_filters)
    filter_indices = np.linspace(0, num_filters - 1, num_filters_to_show, dtype=int)
    
    # Create grid of feature maps
    cols = 4
    rows = (num_filters_to_show + cols - 1) // cols
    
    # Create a grid image
    grid = np.zeros((rows * h, cols * w))
    
    for i, filter_idx in enumerate(filter_indices):
        row = i // cols
        col = i % cols
        # Normalize feature map
        fm = feature_map[:, :, filter_idx]
        fm_normalized = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
        grid[row*h:(row+1)*h, col*w:(col+1)*w] = fm_normalized
    
    ax.imshow(grid, cmap='viridis')
    
    # Layer information above feature maps - only layer number and technical details
    info_text1 = f'{layer_label}'
    info_text2 = f'Layer Name: {layer_name} | Total Filters: {num_filters} | Feature Map Size: {h}×{w}'
    
    ax.text(0.5, 1.05, info_text1, ha='center', va='bottom', 
           fontsize=20, fontweight='bold', color='#2C3E50', transform=ax.transAxes)
    ax.text(0.5, 1.00, info_text2, ha='center', va='bottom', 
           fontsize=13, fontweight='normal', color='#7F8C8D', transform=ax.transAxes)
    
    ax.axis('off')
    
    # Save individual figure
    output_path = os.path.join(FIGURES_DIR, output_files[img_idx])
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#FFFFFF', pad_inches=0.2)
    print(f"[SUCCESS] {output_files[img_idx]} saved!")
    plt.close(fig)

# Also create a detailed version showing more filters
print("\n[INFO] Creating detailed version with more feature maps...")

# Create detailed visualization for first and last layer
fig2, axes = plt.subplots(2, 1, figsize=(20, 14))

# First layer - show more filters
first_layer = all_feature_maps[0]
h1, w1, num_filters1 = first_layer.shape
num_filters_to_show1 = min(32, num_filters1)
filter_indices1 = np.linspace(0, num_filters1 - 1, num_filters_to_show1, dtype=int)

cols1 = 8
rows1 = (num_filters_to_show1 + cols1 - 1) // cols1
grid1 = np.zeros((rows1 * h1, cols1 * w1))

for i, filter_idx in enumerate(filter_indices1):
    row = i // cols1
    col = i % cols1
    fm = first_layer[:, :, filter_idx]
    fm_normalized = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
    grid1[row*h1:(row+1)*h1, col*w1:(col+1)*w1] = fm_normalized

axes[0].imshow(grid1, cmap='viridis')
axes[0].set_title(f'Early Layer Feature Maps (Layer 1)\n{num_filters_to_show1} filters showing edge detection, basic textures', 
                 fontsize=14, fontweight='bold', pad=15)
axes[0].axis('off')

# Last layer - show more filters
last_layer = all_feature_maps[-1]
h2, w2, num_filters2 = last_layer.shape
num_filters_to_show2 = min(32, num_filters2)
filter_indices2 = np.linspace(0, num_filters2 - 1, num_filters_to_show2, dtype=int)

cols2 = 8
rows2 = (num_filters_to_show2 + cols2 - 1) // cols2
grid2 = np.zeros((rows2 * h2, cols2 * w2))

for i, filter_idx in enumerate(filter_indices2):
    row = i // cols2
    col = i % cols2
    fm = last_layer[:, :, filter_idx]
    fm_normalized = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
    grid2[row*h2:(row+1)*h2, col*w2:(col+1)*w2] = fm_normalized

axes[1].imshow(grid2, cmap='viridis')
axes[1].set_title(f'Deep Layer Feature Maps (Final Conv Layer)\n{num_filters_to_show2} filters showing complex tumor patterns and structures', 
                 fontsize=14, fontweight='bold', pad=15)
axes[1].axis('off')

plt.suptitle('Detailed Feature Map Visualization: Early vs Deep Layers', 
            fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.98])

# Save detailed version
output_path_detailed = os.path.join(FIGURES_DIR, "Figure6_Detailed_Feature_Maps.png")
plt.savefig(output_path_detailed, dpi=300, bbox_inches='tight')
print(f"[SUCCESS] Detailed version saved to: {output_path_detailed}")

print("\n" + "=" * 70)
print("[SUCCESS] Figure 6 generation complete!")
print("=" * 70)
print(f"\nGenerated 3 separate image files:")
for i, filename in enumerate(output_files, 1):
    print(f"  {i}. {filename}")
print("\n" + "=" * 70)

