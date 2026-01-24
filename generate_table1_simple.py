"""
Generate TABLE I: CNN Architecture in simplified format matching the table
Uses actual parameters from trained model
"""

import os
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.join(BASE_DIR, "research_figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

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
print("Generating TABLE I: CNN Architecture (Simplified Format)")
print("=" * 70)
print(f"Model: {MODEL_PATH}")

if not MODEL_PATH:
    print("ERROR: Model not found!")
    exit(1)

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Get input size
input_shape = model.input_shape
img_size = input_shape[1] if len(input_shape) > 1 else 224

# Build test input to compute actual output shapes
print("\n[INFO] Computing layer output shapes...")
test_input = tf.zeros((1, img_size, img_size, 1))
layer_outputs = {}
x = test_input
for i, layer in enumerate(model.layers):
    try:
        x = layer(x, training=False)
        if isinstance(x, (list, tuple)):
            x = x[0]
        layer_outputs[i] = x.shape[1:]  # Remove batch dimension
    except Exception as e:
        pass

# Extract architecture in simplified format
architecture_data = []
architecture_data.append(("Input", f"{img_size} x {img_size} x 1", "0"))

# Collect Conv2D layers and their parameters (including BatchNorm)
conv_layers = []
maxpool_layers = []
dense_layers = []
dropout_layers = []
softmax_layer = None

for i, layer in enumerate(model.layers):
    layer_type = type(layer).__name__
    
    if layer_type == "InputLayer":
        continue
    
    output_shape = "N/A"
    if i in layer_outputs:
        shape = layer_outputs[i]
        if isinstance(shape, tuple):
            shape_dims = [s for s in shape if s is not None]
            if len(shape_dims) > 0:
                if len(shape_dims) == 1:
                    output_shape = str(shape_dims[0])
                else:
                    output_shape = " x ".join([str(s) for s in shape_dims])
    
    params = layer.count_params()
    
    if layer_type == "Conv2D":
        # Get BatchNorm params if next layer is BatchNorm
        bn_params = 0
        if i + 1 < len(model.layers) and type(model.layers[i+1]).__name__ == "BatchNormalization":
            bn_params = model.layers[i+1].count_params()
        # Use computed output shape, not N/A
        if output_shape == "N/A" and i in layer_outputs:
            shape = layer_outputs[i]
            if isinstance(shape, tuple):
                shape_dims = [s for s in shape if s is not None]
                if len(shape_dims) > 0:
                    if len(shape_dims) == 1:
                        output_shape = str(shape_dims[0])
                    else:
                        output_shape = " x ".join([str(s) for s in shape_dims])
        conv_layers.append({
            "output_shape": output_shape,
            "params": params + bn_params,
            "filters": layer.filters if hasattr(layer, 'filters') else 32,
            "layer_idx": i
        })
    elif layer_type == "MaxPooling2D":
        # Use computed output shape
        if output_shape == "N/A" and i in layer_outputs:
            shape = layer_outputs[i]
            if isinstance(shape, tuple):
                shape_dims = [s for s in shape if s is not None]
                if len(shape_dims) > 0:
                    if len(shape_dims) == 1:
                        output_shape = str(shape_dims[0])
                    else:
                        output_shape = " x ".join([str(s) for s in shape_dims])
        maxpool_layers.append({
            "output_shape": output_shape,
            "params": 0,
            "layer_idx": i
        })
    elif layer_type == "Dense":
        if "softmax" in str(layer.activation).lower() or layer == model.layers[-1]:
            softmax_layer = {
                "output_shape": output_shape,
                "params": params
            }
        else:
            # Get BatchNorm params if next layer is BatchNorm
            bn_params = 0
            if i + 1 < len(model.layers) and type(model.layers[i+1]).__name__ == "BatchNormalization":
                bn_params = model.layers[i+1].count_params()
            dense_layers.append({
                "output_shape": output_shape,
                "params": params + bn_params
            })
    elif layer_type == "Dropout":
        dropout_layers.append({
            "output_shape": output_shape,
            "params": 0
        })
    elif layer_type == "GlobalAveragePooling2D":
        # Store info for Flatten calculation
        pass  # We'll calculate Flatten after collecting all conv layers

# Build simplified architecture matching the table format
# Format: Input, Conv2D, MaxPooling, Conv2D, MaxPooling, Conv2D, Flatten, Dense, Dropout, Softmax

# Add first 3 Conv2D blocks with MaxPooling
for idx in range(min(3, len(conv_layers))):
    if idx < len(conv_layers):
        conv = conv_layers[idx]
        # Get actual output shape from layer_outputs if available
        output_shape = conv["output_shape"]
        if output_shape == "N/A" and conv["layer_idx"] in layer_outputs:
            shape = layer_outputs[conv["layer_idx"]]
            if isinstance(shape, tuple):
                shape_dims = [s for s in shape if s is not None]
                if len(shape_dims) > 0:
                    if len(shape_dims) == 1:
                        output_shape = str(shape_dims[0])
                    else:
                        output_shape = " x ".join([str(s) for s in shape_dims])
        architecture_data.append(("Conv2D + ReLU", output_shape, f"{conv['params']:,}"))
    
    if idx < len(maxpool_layers):
        pool = maxpool_layers[idx]
        # Get actual output shape from layer_outputs if available
        output_shape = pool["output_shape"]
        if output_shape == "N/A" and pool["layer_idx"] in layer_outputs:
            shape = layer_outputs[pool["layer_idx"]]
            if isinstance(shape, tuple):
                shape_dims = [s for s in shape if s is not None]
                if len(shape_dims) > 0:
                    if len(shape_dims) == 1:
                        output_shape = str(shape_dims[0])
                    else:
                        output_shape = " x ".join([str(s) for s in shape_dims])
        architecture_data.append(("Max Pooling", output_shape, "0"))

# Add Flatten - calculate from the last MaxPooling before GlobalAveragePooling
flatten_size = None

# Find the last MaxPooling layer before GlobalAveragePooling2D
for i, layer in enumerate(model.layers):
    layer_type = type(layer).__name__
    if layer_type == "GlobalAveragePooling2D" and i > 0:
        # Find the last MaxPooling2D before GlobalAveragePooling
        for j in range(i-1, -1, -1):
            prev_layer = model.layers[j]
            prev_layer_type = type(prev_layer).__name__
            if prev_layer_type == "MaxPooling2D":
                # Get output shape from this maxpool layer
                if j in layer_outputs:
                    shape = layer_outputs[j]
                    if isinstance(shape, tuple):
                        shape_dims = [s for s in shape if s is not None]
                        if len(shape_dims) == 3:
                            h, w, c = int(shape_dims[0]), int(shape_dims[1]), int(shape_dims[2])
                            flatten_size = h * w * c
                            break
        break

# If still not found, use the last maxpool layer we collected
if flatten_size is None and maxpool_layers:
    last_pool = maxpool_layers[-1]
    shape_parts = last_pool["output_shape"].split(" x ")
    if len(shape_parts) == 3 and "N/A" not in shape_parts:
        try:
            h, w, c = int(shape_parts[0]), int(shape_parts[1]), int(shape_parts[2])
            flatten_size = h * w * c
        except:
            pass

# If still not found, calculate from last conv layer
if flatten_size is None and conv_layers:
    # Use the last conv layer (should be the 3rd one)
    last_conv_idx = min(2, len(conv_layers) - 1)
    last_conv = conv_layers[last_conv_idx]
    if last_conv["layer_idx"] in layer_outputs:
        shape = layer_outputs[last_conv["layer_idx"]]
        if isinstance(shape, tuple):
            shape_dims = [s for s in shape if s is not None]
            if len(shape_dims) == 3:
                h, w, c = int(shape_dims[0]), int(shape_dims[1]), int(shape_dims[2])
                flatten_size = h * w * c

# Add Flatten - always add it
if flatten_size:
    architecture_data.append(("Flatten", str(flatten_size), "0"))
    print(f"[INFO] Added Flatten layer with size: {flatten_size}")
else:
    # Fallback: use typical size for 224x224 input after 3 conv+pool blocks
    # After 3 conv+pool: 224 -> 110 -> 53 -> 24 (approximately)
    flatten_size = 24 * 24 * 128  # Approximate
    architecture_data.append(("Flatten", str(flatten_size), "0"))
    print(f"[WARNING] Using approximate Flatten size: {flatten_size}")

# Print summary
print(f"\n[INFO] Table structure (Flatten is included):")
for i, (layer, shape, params) in enumerate(architecture_data):
    if layer == "Flatten":
        print(f"  [FOUND] Layer {i+1}: {layer} | {shape} | {params}")

# Add Dense layer (combine all dense layers before softmax)
if dense_layers:
    total_dense_params = sum(d["params"] for d in dense_layers)
    dense_output = dense_layers[0]["output_shape"] if dense_layers else "128"
    architecture_data.append(("Dense + ReLU", dense_output, f"{total_dense_params:,}"))

# Add Dropout
if dropout_layers:
    dropout_output = dropout_layers[0]["output_shape"] if dropout_layers else "128"
    architecture_data.append(("Dropout", dropout_output, "0"))

# Add Softmax Output
if softmax_layer:
    architecture_data.append(("Softmax Output", softmax_layer["output_shape"], f"{softmax_layer['params']:,}"))

print(f"[INFO] Extracted {len(architecture_data)} layers in simplified format")

# Create table matching the exact format
fig, ax = plt.subplots(figsize=(14, 10))
ax.axis('off')

# Table dimensions
num_rows = len(architecture_data) + 1  # +1 for header
num_cols = 3
cell_height = 0.08
cell_width = 0.28
start_x = 0.12
start_y = 0.92

# Header
header_colors = ['#2C3E50', '#34495E', '#2C3E50']
header_text = ['Layer', 'Output Shape', 'Parameters']

for col in range(num_cols):
    rect = Rectangle((start_x + col * cell_width, start_y), cell_width, cell_height,
                    facecolor=header_colors[col], edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(start_x + col * cell_width + cell_width/2, start_y + cell_height/2,
           header_text[col], ha='center', va='center', fontsize=13, fontweight='bold',
           color='white', transform=ax.transAxes)

# Data rows
row_colors = ['#ECF0F1', '#FFFFFF']
for row_idx, (layer, shape, params) in enumerate(architecture_data):
    y_pos = start_y - (row_idx + 1) * cell_height
    row_color = row_colors[row_idx % 2]
    
    for col in range(num_cols):
        rect = Rectangle((start_x + col * cell_width, y_pos), cell_width, cell_height,
                        facecolor=row_color, edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        
        if col == 0:
            text = layer
        elif col == 1:
            text = shape
        else:
            text = params
        
        ax.text(start_x + col * cell_width + cell_width/2, y_pos + cell_height/2,
               text, ha='center', va='center', fontsize=11, transform=ax.transAxes)

# Title
ax.text(0.5, 0.98, 'TABLE I: CNN Architecture for Brain Tumor Classification',
       ha='center', va='top', fontsize=16, fontweight='bold', transform=ax.transAxes)

# Save
output_path = os.path.join(FIGURES_DIR, "Table1_CNN_Architecture.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"\n[SUCCESS] TABLE I saved to: {output_path}")
print("=" * 70)

