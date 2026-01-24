"""Quick test to verify model loading and architecture extraction"""

import os
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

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

if MODEL_PATH:
    print(f"Loading model: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    print("\n" + "="*70)
    print("MODEL ARCHITECTURE SUMMARY")
    print("="*70)
    model.summary()
    
    print("\n" + "="*70)
    print("LAYER DETAILS")
    print("="*70)
    total_params = 0
    for i, layer in enumerate(model.layers):
        layer_type = type(layer).__name__
        params = layer.count_params()
        total_params += params
        
        output_shape = "N/A"
        try:
            if hasattr(layer, 'output_shape') and layer.output_shape:
                shape = layer.output_shape
                if isinstance(shape, tuple):
                    shape_dims = [str(s) for s in shape[1:] if s is not None]
                    output_shape = " x ".join(shape_dims) if shape_dims else "N/A"
        except:
            pass
        
        print(f"{i+1:2d}. {layer_type:25s} | Shape: {str(output_shape):30s} | Params: {params:>12,}")
    
    print("="*70)
    print(f"Total Parameters: {total_params:,}")
    print("="*70)
else:
    print("ERROR: Model not found!")

