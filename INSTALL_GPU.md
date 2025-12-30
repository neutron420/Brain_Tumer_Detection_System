# How to Install GPU Support for TensorFlow

## Quick Installation

### Option 1: Install TensorFlow with CUDA (Recommended)

```bash
pip install tensorflow[and-cuda]
```

This automatically installs TensorFlow with GPU support and all CUDA dependencies.

### Option 2: Manual Installation

If Option 1 doesn't work, follow these steps:

#### Step 1: Install CUDA Toolkit
1. Download CUDA Toolkit from: https://developer.nvidia.com/cuda-downloads
2. Choose your OS (Windows/Linux/Mac)
3. Install the toolkit (usually version 11.8 or 12.x)

#### Step 2: Install cuDNN
1. Download cuDNN from: https://developer.nvidia.com/cudnn
2. Extract the files
3. Copy to your CUDA installation directory

#### Step 3: Install TensorFlow with GPU
```bash
pip install tensorflow[and-cuda]
```

## Verify GPU Installation

After installing, run:

```bash
python check_gpu.py
```

Or test in Python:
```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

If you see your GPU listed, it's working!

## Troubleshooting

### "No GPU detected"
- Make sure NVIDIA drivers are installed: `nvidia-smi` should work
- Install CUDA Toolkit
- Install cuDNN
- Restart your computer after installing CUDA

### "CUDA not found"
- Check CUDA is in your PATH
- Verify CUDA version matches TensorFlow requirements
- Restart terminal/IDE after installing CUDA

### "Out of memory"
- Reduce batch size in training script
- Close other GPU applications

## Current Requirements.txt

The current `requirements.txt` has:
```
tensorflow>=2.10.0
```

To add GPU support, either:
1. Run: `pip install tensorflow[and-cuda]` after installing requirements
2. Or change requirements.txt to: `tensorflow[and-cuda]>=2.10.0`

## Quick Test

After installation, test GPU:
```bash
python check_gpu.py
```

You should see: "Found 1 GPU(s)" if it's working!

