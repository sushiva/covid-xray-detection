<div align="center">

![COVID-19 X-Ray Classification](assets/covid_hero.png)

# 🦠 COVID-19 X-Ray Classification

> Deep learning-based multi-class classification of chest X-rays for COVID-19 diagnosis support

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg)](https://tensorflow.org)
[![Accuracy](https://img.shields.io/badge/Best%20Accuracy-88.46%25-brightgreen.svg)](https://github.com/sushiva/covid-xray-detection)

</div>

---

## 📋 Project Overview

This project implements a **systematic comparison of 4 preprocessing techniques** for COVID-19 X-ray image classification using Artificial Neural Networks (ANNs). The goal is to differentiate between COVID-19, Viral Pneumonia, and Normal chest X-rays.

**🎯 Key Finding**: Simple RGB images outperform complex preprocessing techniques (grayscale, blur, edge detection) by **27-42%**, demonstrating that preserving original image information is critical for medical diagnosis.

---

## 📊 Dataset

- **Total Images**: 251 chest X-ray images (128×128×3)
- **Classes**: 3 categories
  - 🦠 COVID-19: 111 images (44.2%)
  - 🫁 Viral Pneumonia: 70 images (27.9%)
  - ✅ Normal: 70 images (27.9%)
- **Split**:
  - Training: 200 images (79.7%)
  - Validation: 25 images (10.0%)
  - Test: 26 images (10.3%)

---

## 🧠 Model Architectures

This project implements **4 different preprocessing approaches** with the same ANN architecture:

### Model 1: RGB Images (Winner 🏆)
- **Preprocessing**: Original 3-channel RGB images
- **Rationale**: Preserve all color information
- **Test Accuracy**: **88.46%**
- **Architecture**: Flatten → Dense(20) → Dense(10) → Dense(5) → Dense(3)
- **Parameters**: 983,343 trainable

### Model 2: Grayscale Conversion
- **Preprocessing**: RGB → Grayscale (single channel)
- **Rationale**: Reduce dimensionality, match medical imaging standards
- **Test Accuracy**: 61.54%
- **Architecture**: Flatten → Dense(50) → Dense(20) → Dense(10) → Dense(5) → Dense(3)
- **Parameters**: 820,553 trainable

### Model 3: Gaussian Blur
- **Preprocessing**: 3×3 Gaussian filter on RGB
- **Rationale**: Noise reduction
- **Test Accuracy**: 46.15%
- **Architecture**: Same as Model 2
- **Parameters**: 2,458,953 trainable

### Model 4: Laplacian Edge Detection
- **Preprocessing**: Edge detection on grayscale
- **Rationale**: Highlight boundaries and structural features
- **Test Accuracy**: 46.15%
- **Architecture**: Same as Model 2
- **Parameters**: 820,553 trainable
- **Note**: Severe overfitting (93% train vs 46% test)

---

## 📁 Project Structure

```
covid-xray-detection/
├── 📝 config/
│   ├── model1_ann_rgb.yaml         # RGB model config
│   ├── model2_ann_grayscale.yaml   # Grayscale config
│   ├── model3_ann_blur.yaml        # Gaussian blur config
│   └── model4_ann_laplacian.yaml   # Laplacian config
├── 💾 data/
│   ├── raw/                        # Original data
│   │   ├── CovidImages.npy
│   │   └── CovidLabels.csv
│   └── processed/                  # Preprocessed splits
├── 🤖 models/
│   ├── model1_ann_rgb_best.h5
│   ├── model2_ann_grayscale_best.h5
│   ├── model3_ann_blur_best.h5
│   └── model4_ann_laplacian_best.h5
├── 📓 notebooks/
│   └── comparison_analysis.md      # Implementation vs notebook comparison
├── 📈 outputs/
│   ├── training/                   # Training plots
│   ├── evaluation/                 # Confusion matrices
│   └── comparison/                 # Model comparison
├── 🔧 src/
│   ├── models/                     # Model architectures
│   ├── preprocessing/              # 4 preprocessing pipelines
│   ├── data_loader.py             # Data loading
│   ├── train_all_models.py        # Train all models
│   └── compare_models.py          # Generate comparison report
├── 📚 docs/
│   └── presentation_content.md    # Business presentation
└── 📄 requirements.txt             # Dependencies
```

---

## 🚀 Quick Start

### 1️⃣ Setup Environment

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install tensorflow numpy pandas opencv-python scikit-learn matplotlib seaborn pyyaml
```

### 2️⃣ Add Data

Place your data files in `data/raw/`:
- `CovidImages.npy` (251, 128, 128, 3)
- `CovidLabels.csv`

### 3️⃣ Train All Models

```bash
# Train all 4 models with different preprocessing
bash train_all_models.sh
```

Or train individually:
```bash
python src/train_model.py --config config/model1_ann_rgb.yaml
```

### 4️⃣ Generate Comparison Report

```bash
python src/compare_models.py
```

---

## 📊 Model Performance Comparison

### Test Accuracy Results

| Model | Preprocessing | Test Accuracy | Train-Test Gap | Parameters |
|-------|---------------|---------------|----------------|------------|
| **Model 1** | RGB (Original) | **88.46%** | 6.0% | 983K |
| Model 2 | Grayscale | 61.54% | 8.0% | 821K |
| Model 3 | Gaussian Blur | 46.15% | 35.4% | 2.46M |
| Model 4 | Laplacian Edges | 46.15% | **47.0%** | 821K |

### Visualization

![Model Comparison](outputs/comparison/model_comparison.png)

![Confusion Matrices](outputs/comparison/all_confusion_matrices.png)

---

## 🎯 Results - Model 1 (Best Model)

### Test Set Performance:
- **Accuracy**: 88.46% 🎯
- **Precision**: 90.47%
- **Recall**: 88.46%
- **F1-Score**: 87.45%

### Training Details:
- **Epochs**: 15
- **Batch Size**: 128
- **Optimizer**: Adam
- **Loss**: Categorical Crossentropy
- **Early Stopping**: Not used (model stable)

### Confusion Matrix

![Model 1 Confusion Matrix](outputs/evaluation/model1_ann_rgb_confusion_matrix.png)

---

## 💡 Key Insights

### 1. **Preprocessing Critically Impacts Performance**
- 42% accuracy difference between best (RGB) and worst (Laplacian/Blur)
- Medical images benefit from **preserving original information**
- Aggressive preprocessing (blur, edge detection) **degraded** performance

### 2. **Grayscale Underperformed Expectations**
- Despite X-rays being naturally grayscale, RGB version performed 27% better
- Color-coded or enhanced medical images contain diagnostic value
- Loss of information outweighed dimensionality reduction benefits

### 3. **Overfitting Risk with Small Datasets**
- Edge detection model: 93% train vs 46% test (47% gap!)
- Only 251 total images (26 test images)
- With such small data, model can memorize training patterns

### 4. **Simple Approaches Often Win**
- RGB baseline outperformed all "sophisticated" preprocessing
- Domain knowledge matters: medical images are diagnostic as-is
- Don't over-engineer without empirical validation

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| 🧠 Framework | TensorFlow 2.0+, Keras |
| 🖼️ Image Processing | OpenCV, NumPy |
| 📊 Data Processing | Pandas, NumPy |
| 📈 Visualization | Matplotlib, Seaborn |
| 📏 Metrics | scikit-learn |
| 📝 Config | PyYAML |

---

## 🔬 Preprocessing Techniques Explained

### RGB (Model 1)
```python
# Simply normalize to [0, 1]
X = images / 255.0
```

### Grayscale (Model 2)
```python
X_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
X_gray = X_gray / 255.0
```

### Gaussian Blur (Model 3)
```python
X_blur = cv2.GaussianBlur(image, (3, 3), 0)
X_blur = X_blur / 255.0
```

### Laplacian Edge Detection (Model 4)
```python
X_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
X_lap = cv2.Laplacian(X_gray, cv2.CV_64F)
X_lap = (X_lap - X_lap.min()) / (X_lap.max() - X_lap.min())
```

---

## 📚 Business Insights

### Strategic Recommendations

1. **Deploy RGB-based model** as decision support tool
   - 88.46% accuracy suitable for screening assistance
   - Must require physician verification (not autonomous decision)
   - Integrate into hospital X-ray workflow

2. **Data Collection is Critical**
   - Current 251 images insufficient for production
   - Target: 10,000+ images with diverse demographics
   - Partner with multiple hospitals for variation

3. **Model Limitations**
   - Small test set (26 images) leads to high variance
   - Not a replacement for medical professionals
   - Requires clinical validation before deployment

4. **Future Enhancements**
   - Implement CNNs (ResNet, EfficientNet) for better feature extraction
   - Use transfer learning from ImageNet or medical imaging datasets
   - Ensemble multiple models for robustness
   - Add Grad-CAM for explainability

---

## 🚀 Future Work

### Next Steps
1. 🎪 **Expand Dataset** - Collect 10,000+ labeled X-rays
2. 🧠 **Implement CNNs** - Replace ANNs with convolutional architectures
3. 🔄 **Transfer Learning** - Use pretrained medical imaging models
4. 🎨 **Explainable AI** - Grad-CAM visualization for decision transparency
5. 🌐 **API Deployment** - FastAPI backend for integration
6. 📊 **Clinical Validation** - Partner with hospitals for real-world testing
7. 🏥 **Regulatory Approval** - Pursue FDA/medical device certification

---

## 📖 Documentation

- 📊 [Presentation Content](docs/presentation_content.md) - Business presentation with all visualizations
- 📝 [Comparison Analysis](notebooks/comparison_analysis.md) - Notebook vs implementation comparison

---

## 📝 License

Academic project - for educational purposes only. Not intended for clinical use without proper validation and regulatory approval.

---

## 🙏 Acknowledgments

- **Dataset**: COVID-19 X-ray image dataset
- **Framework**: TensorFlow/Keras team
- **Inspiration**: Medical AI research community

---

## 👤 Author

**Sudhir Shivaram**
📧 Email: shivaram.sudhir@gmail.com
🔗 GitHub: [@sushiva](https://github.com/sushiva)

---

<div align="center">

**Made with ❤️ for Academic Excellence**

[⭐ Star this repo](https://github.com/sushiva/covid-xray-detection) | [🐛 Report Bug](https://github.com/sushiva/covid-xray-detection/issues) | [💡 Request Feature](https://github.com/sushiva/covid-xray-detection/issues)

</div>
