# GPU Setup and Training Guide

## Quick Start

### Step 1: Check Your GPU

```bash
python check_gpu.py
```

This will tell you:
- If GPU is detected
- GPU model and memory
- If mixed precision is available
- Recommendations for your setup

### Step 2: Train with GPU

```bash
python train_ensemble_gpu.py
```

## GPU Requirements

### Hardware
- **NVIDIA GPU** with CUDA support (GTX 1050 or better recommended)
- **Minimum 4GB VRAM** (6GB+ recommended for batch_size=64)
- **8GB+ system RAM**

### Software Requirements

1. **CUDA Toolkit** (11.8 or 12.x)
   - Download: https://developer.nvidia.com/cuda-downloads
   - Install for your OS

2. **cuDNN Library**
   - Download: https://developer.nvidia.com/cudnn
   - Extract and copy to CUDA directory

3. **TensorFlow with GPU Support**
   ```bash
   pip install tensorflow[and-cuda]
   ```
   OR
   ```bash
   pip install tensorflow-gpu
   ```

## GPU vs CPU Comparison

| Feature | CPU Training | GPU Training |
|---------|-------------|--------------|
| **Script** | `train_ensemble.py` | `train_ensemble_gpu.py` |
| **Batch Size** | 32 | 64-128 |
| **Training Time** | 8-12 hours | 2-4 hours |
| **Speedup** | 1x | 4-6x faster |
| **Mixed Precision** | No | Yes (2x additional speedup) |

## GPU Optimizations Enabled

### 1. **Larger Batch Sizes**
- CPU: batch_size=32
- GPU: batch_size=64 (can increase to 128 if you have more VRAM)

### 2. **Mixed Precision (FP16)**
- Uses half-precision (FP16) for 2x speedup
- Automatically enabled if supported
- No accuracy loss

### 3. **GPU Memory Growth**
- Prevents allocating all GPU memory at once
- Allows multiple models to train without memory issues

### 4. **Parallel Data Loading**
- Uses multiple workers for data preprocessing
- Keeps GPU fed with data

## Troubleshooting

### "No GPU detected"

**Solution:**
1. Check NVIDIA drivers are installed:
   ```bash
   nvidia-smi
   ```
   Should show your GPU info

2. Install CUDA Toolkit:
   - Download from NVIDIA website
   - Install matching version

3. Install cuDNN:
   - Extract to CUDA directory
   - Add to PATH

4. Reinstall TensorFlow:
   ```bash
   pip uninstall tensorflow
   pip install tensorflow[and-cuda]
   ```

### "Out of Memory" Error

**Solutions:**
1. Reduce batch size in `train_ensemble_gpu.py`:
   ```python
   BATCH_SIZE = 32  # Instead of 64
   ```

2. Train one model at a time (modify script)

3. Close other GPU applications

### "CUDA not found"

**Solution:**
1. Verify CUDA installation:
   ```bash
   nvcc --version
   ```

2. Check environment variables:
   - CUDA_PATH should be set
   - PATH should include CUDA bin directory

3. Restart terminal/IDE after installing CUDA

## Performance Tips

### Maximum Speed
1. **Use GPU script**: `train_ensemble_gpu.py`
2. **Increase batch size** if you have VRAM:
   - 8GB VRAM: batch_size=64
   - 12GB+ VRAM: batch_size=128
3. **Enable mixed precision**: Already enabled in GPU script
4. **Close other applications**: Free up GPU memory

### Memory Optimization
- If you get OOM errors, reduce batch_size
- Use `tf.config.experimental.set_memory_growth(gpu, True)` (already in script)

## Expected Training Times

### With GPU (RTX 3060 / GTX 1660):
- **Single Model**: 30-60 minutes
- **Full Ensemble (5 models)**: 2-4 hours

### With CPU:
- **Single Model**: 2-3 hours
- **Full Ensemble (5 models)**: 8-12 hours

## Verification

After training starts, you should see:
```
[SUCCESS] Found 1 GPU(s)
  GPU 0: /physical_device:GPU:0
[SUCCESS] Mixed precision (FP16) enabled - 2x faster training!
```

And during training, GPU usage should be high (check with `nvidia-smi`).

## Next Steps

1. Run `python check_gpu.py` to verify setup
2. If GPU detected, use `python train_ensemble_gpu.py`
3. If no GPU, use `python train_ensemble.py` (CPU version)

---

**Note**: GPU training is 4-6x faster and highly recommended if you have an NVIDIA GPU!

