<div align="center">

# Brain Tumor Detection System

<br/>

<div>
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/Grad--CAM-Visualization-orange?style=for-the-badge" alt="Grad-CAM">
</div>

<br/>

**An advanced deep learning system for automated brain tumor detection from MRI scans using ensemble CNN models, featuring GPU acceleration, Grad-CAM visualization, and high-accuracy classification.**

<p>
  <a href="#about-the-project">About</a> •
  <a href="#key-features">Features</a> •
  <a href="#getting-started">Getting Started</a> •
  <a href="#contributing">Contributing</a> •
  <a href="#license">License</a>
</p>

[**Report a Bug**](https://github.com/neutron420/Brain_Tumer_Detection_System/issues) · [**Request a Feature**](https://github.com/neutron420/Brain_Tumer_Detection_System/issues)

</div>

## About The Project

This Brain Tumor Detection System leverages state-of-the-art deep learning techniques to automatically detect and classify brain tumors from MRI scans. The system employs ensemble learning with multiple Convolutional Neural Network (CNN) architectures to achieve high accuracy and reliability. With GPU acceleration support and Grad-CAM visualization, the system provides both performance and interpretability for medical diagnosis applications.

### Built With

This research project utilizes cutting-edge deep learning frameworks and medical imaging libraries.

* **Language:** [Python](https://www.python.org/) 3.8+
* **Deep Learning:** [TensorFlow](https://www.tensorflow.org/), [Keras](https://keras.io/)
* **Computer Vision:** [OpenCV](https://opencv.org/)
* **Numerical Computing:** [NumPy](https://numpy.org/), [SciPy](https://scipy.org/)
* **Data Visualization:** [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/)
* **GPU Acceleration:** [CUDA](https://developer.nvidia.com/cuda-toolkit), [cuDNN](https://developer.nvidia.com/cudnn)
* **Explainability:** [Grad-CAM](https://arxiv.org/abs/1610.02391) (Gradient-weighted Class Activation Mapping)
* **Image Processing:** PIL, scikit-image

## Key Features

* **Ensemble Learning:** Multiple CNN architectures combined for superior accuracy
* **GPU Acceleration:** Full CUDA support for fast training and inference
* **Grad-CAM Visualization:** Explainable AI showing which regions influence predictions
* **Advanced CNN Architecture:** Custom deep learning models optimized for medical imaging
* **MRI Image Processing:** Automated preprocessing pipeline for brain MRI scans
* **High Accuracy Classification:** State-of-the-art performance on brain tumor detection
* **Multiple Model Support:** Train and compare different CNN architectures
* **Batch Prediction:** Process multiple images efficiently
* **Research-Ready:** Comprehensive evaluation metrics and visualization tools
* **MAT to PNG Conversion:** Support for MATLAB medical imaging formats

## Project Structure

```
brain-tumor-detection/
├── research_figures/              # Generated research visualizations
├── train_cnn_advanced.py         # Advanced CNN model training
├── train_ensemble.py             # Ensemble model training (CPU)
├── train_ensemble_gpu.py         # Ensemble model training (GPU-optimized)
├── predict_ensemble.py           # Ensemble prediction pipeline
├── test_single_image_gradcam_TRUE_FINAL.py  # Grad-CAM visualization
├── generate_all_figures.py       # Research figure generation
├── convert_mat_to_png.py         # MATLAB to PNG converter
├── check_gpu.py                  # GPU availability checker
├── requirements.txt              # Python dependencies
├── ENSEMBLE_GUIDE.md             # Ensemble learning documentation
├── GPU_SETUP_GUIDE.md            # GPU setup instructions
└── INSTALL_GPU.md                # GPU installation guide
```

## Getting Started

### Prerequisites

**System Requirements:**
* Python 3.8 or higher
* NVIDIA GPU with CUDA support (recommended)
* 8GB+ RAM
* 50GB+ free disk space for datasets and models

**Required Software:**
* CUDA Toolkit (for GPU acceleration)
* cuDNN library
* Anaconda or virtualenv (recommended)

### Installation

1.  **Clone the repository:**
    ```sh
    git clone https://github.com/neutron420/Brain_Tumer_Detection_System.git
    cd Brain_Tumer_Detection_System
    ```

2.  **Create a virtual environment:**
    ```sh
    python -m venv venv
    
    # On Windows
    venv\Scripts\activate
    
    # On Linux/Mac
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```sh
    pip install -r requirements.txt
    ```

4.  **Verify GPU setup (optional but recommended):**
    ```sh
    python check_gpu.py
    ```
    This will display your GPU information and confirm TensorFlow can access it.

5.  **Prepare your dataset:**
    - Place MRI images in appropriate directories
    - Convert MATLAB files if needed:
      ```sh
      python convert_mat_to_png.py
      ```

### GPU Setup

For detailed GPU installation instructions, refer to:
* [GPU_SETUP_GUIDE.md](./GPU_SETUP_GUIDE.md) - Comprehensive GPU setup
* [INSTALL_GPU.md](./INSTALL_GPU.md) - Step-by-step installation

**Quick GPU Setup:**
```sh
# Install CUDA Toolkit (version compatible with your TensorFlow)
# Install cuDNN library
# Verify installation
python check_gpu.py
```

## Usage

### Training Models

**Train Advanced CNN Model:**
```sh
python train_cnn_advanced.py
```

**Train Ensemble Model (CPU):**
```sh
python train_ensemble.py
```

**Train Ensemble Model (GPU-Accelerated):**
```sh
python train_ensemble_gpu.py
```

### Making Predictions

**Ensemble Prediction:**
```sh
python predict_ensemble.py --image path/to/mri_scan.png
```

**Single Image with Grad-CAM Visualization:**
```sh
python test_single_image_gradcam_TRUE_FINAL.py --image path/to/mri_scan.png
```

### Generating Research Figures

Generate all visualization and analysis figures:
```sh
python generate_all_figures.py
```

Figures will be saved in the `research_figures/` directory.

## Model Architecture

### Ensemble Approach

The system employs ensemble learning combining multiple CNN architectures:

* **VGG-based Networks:** Deep convolutional layers for feature extraction
* **ResNet-inspired Models:** Skip connections for better gradient flow
* **Custom CNN Architectures:** Optimized for medical imaging characteristics

**Ensemble Strategy:**
* Multiple models trained independently
* Predictions combined using weighted voting
* Confidence scores aggregated for final classification

### Grad-CAM Visualization

Grad-CAM (Gradient-weighted Class Activation Mapping) provides visual explanations:
* Highlights regions of the brain that influence the model's decision
* Helps validate model behavior and identify potential issues
* Supports clinical interpretability and trust

## Dataset

The system is designed to work with brain MRI datasets containing:
* Tumor images (various types)
* Non-tumor/healthy brain images

**Supported Formats:**
* PNG, JPG, JPEG
* MATLAB .mat files (converted to PNG)

**Preprocessing Pipeline:**
* Image resizing and normalization
* Data augmentation (rotation, flipping, brightness adjustment)
* Train/validation/test split

## Performance Metrics

The system evaluates models using:
* **Accuracy:** Overall classification accuracy
* **Precision:** True positive rate
* **Recall:** Sensitivity to tumor detection
* **F1-Score:** Harmonic mean of precision and recall
* **Confusion Matrix:** Detailed classification breakdown
* **ROC Curve:** Receiver Operating Characteristic analysis
* **AUC Score:** Area Under the Curve

## Research Documentation

### Ensemble Learning

For detailed information about the ensemble approach:
```sh
cat ENSEMBLE_GUIDE.md
```

Topics covered:
* Ensemble architecture design
* Model combination strategies
* Training best practices
* Performance optimization

### GPU Optimization

GPU acceleration significantly speeds up training:
* **CPU Training:** Hours to days
* **GPU Training:** Minutes to hours

See [GPU_SETUP_GUIDE.md](./GPU_SETUP_GUIDE.md) for optimization tips.

## Results Visualization

The system generates comprehensive research figures:

* **Training History:** Loss and accuracy curves
* **Confusion Matrices:** Classification performance
* **ROC Curves:** Model discrimination ability
* **Grad-CAM Heatmaps:** Visual explanations
* **Sample Predictions:** Model output examples

All figures saved in `research_figures/` directory.

## Advanced Features

### Data Augmentation

Automatic augmentation techniques:
* Random rotation
* Horizontal/vertical flipping
* Brightness and contrast adjustment
* Gaussian noise addition
* Zoom and shift transformations

### Model Checkpointing

Automatic saving of best models:
* Save weights during training
* Early stopping to prevent overfitting
* Learning rate scheduling
* Model versioning

### Batch Processing

Efficient processing of multiple images:
```python
python predict_ensemble.py --batch_dir path/to/images/
```

## Contributing

Contributions are what make the open-source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

If you have a suggestion that would make this better, please fork the repo and create a pull request. You can also simply open an issue with the tag "enhancement".

1.  Fork the Project
2.  Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the Branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{brain_tumor_detection_2024,
  author = {neutron420},
  title = {Brain Tumor Detection System},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/neutron420/Brain_Tumer_Detection_System}
}
```

## License

Distributed under the MIT License. See `LICENSE` for more information.

## Acknowledgments

* Original fork from [kIRTIRAJSHARMA/Brain_Tumer_Detection_System](https://github.com/kIRTIRAJSHARMA/Brain_Tumer_Detection_System)
* Brain MRI dataset providers
* TensorFlow and Keras development teams
* Grad-CAM research paper authors
* Medical imaging research community

## Contact

Project Link: [https://github.com/neutron420/Brain_Tumer_Detection_System](https://github.com/neutron420/Brain_Tumer_Detection_System)

## Disclaimer

This system is designed for research and educational purposes. It should not be used as a substitute for professional medical diagnosis. Always consult qualified healthcare professionals for medical decisions.
