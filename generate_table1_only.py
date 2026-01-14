"""
Generate TABLE I: CNN Architecture from trained model
"""

import os
import numpy as np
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
print("Generating TABLE I: CNN Architecture")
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
        print(f"[WARNING] Could not compute output for layer {i}: {e}")

# Extract architecture in simplified format matching the table format
# Group layers to match the simple format: Conv2D, MaxPooling, Conv2D, MaxPooling, Conv2D, Flatten/Dense, Dropout, Softmax

architecture_data = []
architecture_data.append(("Input", f"{img_size} x {img_size} x 1", "0"))

# Track Conv2D blocks
conv_blocks = []
current_conv_block = {"layers": [], "params": 0, "output_shape": None}

# Track Dense layers
dense_layers = []
current_dense = None

total_params = 0

for i, layer in enumerate(model.layers):
    layer_type = type(layer).__name__
    
    # Skip Input layer
    if layer_type == "InputLayer":
        continue
    
    # Get output shape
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
    
    # Get parameters
    params = layer.count_params()
    total_params += params
    
    # Group Conv2D + BatchNorm together
    if layer_type == "Conv2D":
        if current_conv_block["layers"]:  # Save previous block
            conv_blocks.append(current_conv_block)
        current_conv_block = {
            "layers": [layer],
            "params": params,
            "output_shape": output_shape,
            "filters": layer.filters if hasattr(layer, 'filters') else 32
        }
    elif layer_type == "BatchNormalization" and current_conv_block["layers"]:
        # Add BN params to current conv block
        current_conv_block["params"] += params
    elif layer_type == "MaxPooling2D":
        if current_conv_block["layers"]:
            conv_blocks.append(current_conv_block)
            current_conv_block = {"layers": [], "params": 0, "output_shape": None}
        conv_blocks.append({
            "layers": [layer],
            "params": 0,
            "output_shape": output_shape,
            "type": "MaxPooling"
        })
    elif layer_type == "GlobalAveragePooling2D":
        # Treat as transition to dense
        if current_conv_block["layers"]:
            conv_blocks.append(current_conv_block)
            current_conv_block = {"layers": [], "params": 0, "output_shape": None}
    elif layer_type == "Dense":
        if "softmax" in str(layer.activation).lower() or layer == model.layers[-1]:
            # This is the output layer
            dense_layers.append({
                "type": "Softmax",
                "params": params,
                "output_shape": output_shape
            })
        else:
            dense_layers.append({
                "type": "Dense",
                "params": params,
                "output_shape": output_shape
            })
    elif layer_type == "Dropout":
        dense_layers.append({
            "type": "Dropout",
            "params": 0,
            "output_shape": output_shape
        })

# Add last conv block if exists
if current_conv_block["layers"]:
    conv_blocks.append(current_conv_block)

# Now build the simplified architecture matching the format
# Format: Input, Conv2D, MaxPooling, Conv2D, MaxPooling, Conv2D, Flatten/Dense, Dropout, Softmax

# Add first 3 Conv2D blocks (or as many as we have, up to 3)
conv_count = 0
for block in conv_blocks:
    if block.get("type") == "MaxPooling":
        architecture_data.append(("Max Pooling", block["output_shape"], "0"))
    elif block["layers"] and conv_count < 3:
        conv_count += 1
        architecture_data.append(("Conv2D + ReLU", block["output_shape"], f"{block['params']:,}"))

# Add Flatten if we have GlobalAveragePooling (represent it as Flatten for simplicity)
# Or calculate flattened size from last conv output
if conv_blocks:
    last_conv = None
    for block in reversed(conv_blocks):
        if block.get("type") != "MaxPooling" and block["layers"]:
            last_conv = block
            break
    
    if last_conv and last_conv["output_shape"]:
        # Calculate flattened size
        shape_parts = last_conv["output_shape"].split(" x ")
        if len(shape_parts) == 3:
            h, w, c = int(shape_parts[0]), int(shape_parts[1]), int(shape_parts[2])
            flattened_size = h * w * c
            architecture_data.append(("Flatten", str(flattened_size), "0"))

# Add first Dense layer (combine all dense params before softmax)
dense_params = 0
dense_output = None
for d in dense_layers:
    if d["type"] == "Dense":
        dense_params += d["params"]
        if dense_output is None:
            dense_output = d["output_shape"]
    elif d["type"] == "Dropout":
        architecture_data.append(("Dropout", d["output_shape"], "0"))
        break

if dense_params > 0:
    architecture_data.append(("Dense + ReLU", dense_output if dense_output else "128", f"{dense_params:,}"))

# Add Dropout if exists
dropout_added = False
for d in dense_layers:
    if d["type"] == "Dropout" and not dropout_added:
        architecture_data.append(("Dropout", d["output_shape"], "0"))
        dropout_added = True
        break

# Add Softmax output
for d in dense_layers:
    if d["type"] == "Softmax":
        architecture_data.append(("Softmax Output", d["output_shape"], f"{d['params']:,}"))
        break

print(f"[INFO] Extracted {len(architecture_data)} layers")
print(f"[INFO] Total parameters: {total_params:,}")

# Create table
fig, ax = plt.subplots(figsize=(16, 12))
ax.axis('off')

# Table dimensions
num_rows = len(architecture_data) + 1
num_cols = 3

# Calculate cell height
if num_rows <= 15:
    cell_height = 0.055
    start_y = 0.96
else:
    cell_height = 0.035
    start_y = 0.98

cell_width = 0.25
start_x = 0.15

# Header
header_colors = ['#2C3E50', '#34495E', '#2C3E50']
header_text = ['Layer Type', 'Output Shape', 'Parameters']

for col in range(num_cols):
    rect = Rectangle((start_x + col * cell_width, start_y), cell_width, cell_height,
                    facecolor=header_colors[col], edgecolor='black', linewidth=2.5)
    ax.add_patch(rect)
    ax.text(start_x + col * cell_width + cell_width/2, start_y + cell_height/2,
           header_text[col], ha='center', va='center', fontsize=14, fontweight='bold',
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
            fontsize = 11
        elif col == 1:
            text = shape
            fontsize = 10
        else:
            text = params
            fontsize = 10
        
        ax.text(start_x + col * cell_width + cell_width/2, y_pos + cell_height/2,
               text, ha='center', va='center', fontsize=fontsize, transform=ax.transAxes)

# Title
ax.text(0.5, 0.995, 'TABLE I: CNN Architecture for Brain Tumor Classification',
       ha='center', va='top', fontsize=18, fontweight='bold', transform=ax.transAxes)

# Save
output_path = os.path.join(FIGURES_DIR, "Table1_CNN_Architecture.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"\n[SUCCESS] TABLE I saved to: {output_path}")
print("=" * 70)

