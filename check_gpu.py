"""
Check GPU Availability and Configuration
Run this first to verify your GPU setup
"""

import tensorflow as tf
import sys

print("="*70)
print("GPU CHECK - TensorFlow Configuration")
print("="*70)

# Check TensorFlow version
print(f"\nTensorFlow Version: {tf.__version__}")

# Check for GPU
print("\n" + "-"*70)
print("GPU Detection:")
print("-"*70)

gpus = tf.config.list_physical_devices('GPU')

if len(gpus) == 0:
    print("[WARNING] No GPU detected!")
    print("[INFO] TensorFlow will use CPU (slower)")
    print("\nTo use GPU, you need:")
    print("  1. NVIDIA GPU with CUDA support")
    print("  2. CUDA Toolkit installed")
    print("  3. cuDNN library installed")
    print("  4. tensorflow-gpu or tensorflow[and-cuda] package")
else:
    print(f"[SUCCESS] Found {len(gpus)} GPU(s):")
    for i, gpu in enumerate(gpus):
        print(f"  GPU {i}: {gpu.name}")
    
    # Get GPU details
    print("\n" + "-"*70)
    print("GPU Details:")
    print("-"*70)
    for i, gpu in enumerate(gpus):
        try:
            details = tf.config.experimental.get_device_details(gpu)
            print(f"\nGPU {i} ({gpu.name}):")
            for key, value in details.items():
                print(f"  {key}: {value}")
        except:
            print(f"\nGPU {i} ({gpu.name}):")
            print("  (Details not available)")
    
    # Check if GPU is being used
    print("\n" + "-"*70)
    print("GPU Memory Configuration:")
    print("-"*70)
    for gpu in gpus:
        try:
            memory_info = tf.config.experimental.get_memory_info(gpu)
            print(f"\n{gpu.name}:")
            print(f"  Current: {memory_info['current'] / 1024**3:.2f} GB")
            print(f"  Peak: {memory_info['peak'] / 1024**3:.2f} GB")
        except:
            print(f"\n{gpu.name}:")
            print("  (Memory info not available)")

# Check mixed precision
print("\n" + "-"*70)
print("Mixed Precision (FP16) Support:")
print("-"*70)
try:
    policy = tf.keras.mixed_precision.Policy('mixed_float16')
    print("[SUCCESS] Mixed precision available")
    print("[INFO] Can use FP16 for faster training (2x speedup)")
except:
    print("[INFO] Mixed precision not available (using FP32)")

# Test GPU computation
print("\n" + "-"*70)
print("GPU Computation Test:")
print("-"*70)
try:
    with tf.device('/GPU:0' if len(gpus) > 0 else '/CPU:0'):
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
        c = tf.matmul(a, b)
    device_used = c.device
    print(f"[SUCCESS] Computation test passed")
    print(f"[INFO] Using device: {device_used}")
except Exception as e:
    print(f"[ERROR] GPU computation test failed: {e}")

print("\n" + "="*70)
print("RECOMMENDATIONS:")
print("="*70)

if len(gpus) == 0:
    print("\n[INFO] No GPU detected. Training will be slower.")
    print("[INFO] For CPU training:")
    print("  - Use batch_size=16 or 32")
    print("  - Training time: 8-12 hours for ensemble")
    print("\n[INFO] To enable GPU:")
    print("  1. Install CUDA Toolkit: https://developer.nvidia.com/cuda-downloads")
    print("  2. Install cuDNN: https://developer.nvidia.com/cudnn")
    print("  3. Reinstall TensorFlow: pip install tensorflow[and-cuda]")
else:
    print("\n[SUCCESS] GPU detected! You can use GPU-optimized training.")
    print("[INFO] For GPU training:")
    print("  - Use batch_size=64 or 128 (larger batches)")
    print("  - Enable mixed precision (FP16) for 2x speedup")
    print("  - Training time: 2-4 hours for ensemble (much faster!)")
    print("\n[INFO] Use train_ensemble_gpu.py for optimized GPU training")

print("\n" + "="*70)

