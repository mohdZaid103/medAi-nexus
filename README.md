
# MedAI-Nexus: AI-Powered Chest X-Ray Classification System

An AI-based medical imaging project that classifies chest X-ray images into four categories using deep learning and machine learning techniques.

The project combines **CLAHE image enhancement, data augmentation, DenseNet121 feature extraction, CNN classification, and Support Vector Machine (SVC)** to investigate automated chest X-ray classification.

---

## 1. Project Overview

Chest X-ray imaging is widely used to examine respiratory conditions. This project explores how artificial intelligence can assist in classifying chest X-ray images into different diagnostic categories.

The system uses two complementary approaches:

- **DenseNet121-based CNN:** A deep learning classifier with a custom classification head.
- **DenseNet121 + SVC:** DenseNet121 extracts image features, which are then classified using an RBF-kernel Support Vector Classifier.

The models classify images into four categories:

1. COVID
2. Lung Opacity
3. Normal
4. Pneumonia

> This project is an experimental academic research prototype and is not intended to replace professional medical diagnosis.

---

## 2. Key Features

- Four-class chest X-ray classification.
- CLAHE-based image enhancement.
- Data augmentation to improve training diversity.
- Transfer learning using ImageNet-pretrained DenseNet121.
- CNN-based image classification.
- DenseNet121 feature extraction with SVC classification.
- Performance evaluation using accuracy, precision, recall, F1-score and ROC-AUC.
- Confusion matrices and ROC curve visualization.
- Source-wise evaluation across two datasets.
- Duplicate image detection using SHA256 hashing.

---

## 3. Dataset Information

The project combines two publicly available datasets.

### Dataset 1: COVID-19 Radiography Database

Source: https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database

Original categories:

- COVID
- Lung Opacity
- Normal
- Viral Pneumonia

### Dataset 2: Chest X-Ray Images (Pneumonia)

Source: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Original categories:

- NORMAL
- PNEUMONIA

### Unified Class Mapping

| Original Category | Unified Category |
|---|---|
| COVID | COVID |
| Lung_Opacity | Lung_Opacity |
| Normal | Normal |
| Viral Pneumonia | Pneumonia |
| NORMAL | Normal |
| PNEUMONIA | Pneumonia |

The datasets are mapped into four common classes to support combined model training and evaluation.

### Dataset Splitting

- COVID-19 Radiography Database: stratified 70% training, 15% validation and 15% testing.
- Chest X-Ray Pneumonia: original train, validation and test partitions preserved.
- Exact duplicate images are checked using SHA256 hashing.
- Test data is kept separate from model training.

The combined dataset after duplicate exclusion contains:

| Partition | Images |
|---|---:|
| Training | 19,972 |
| Validation | 3,180 |
| Testing | 3,783 |
| **Total** | **26,935** |

---

## 4. Methodology

### 4.1 Image Preprocessing

Images undergo the following preprocessing operations:

1. Image loading and resizing to 224 × 224 pixels.
2. Conversion to grayscale.
3. CLAHE (Contrast Limited Adaptive Histogram Equalization) for contrast enhancement.
4. Conversion to RGB format for compatibility with DenseNet121.
5. DenseNet121-specific input preprocessing.

### 4.2 Data Augmentation

Online data augmentation is used during CNN training.

Techniques include:

- Random rotation.
- Random translation.
- Random zoom.
- Random contrast adjustment.

These transformations introduce image variations and help improve model generalization.

### 4.3 CNN Architecture: DenseNet121

DenseNet121 is used as the pretrained feature-learning backbone.

Architecture:

- ImageNet-pretrained DenseNet121.
- Global Average Pooling.
- Dropout (0.35).
- Dense output layer with four neurons.
- Softmax activation.
- Adam optimizer.

The DenseNet121 base is frozen during the reported training experiment. The custom classification head is trained for five epochs.

### 4.4 DenseNet121 + SVC

A second classification approach combines deep learning feature extraction with traditional machine learning.

Pipeline:

1. CLAHE-preprocessed X-ray images are passed through DenseNet121.
2. Deep image features are extracted.
3. StandardScaler normalizes the extracted features.
4. An RBF-kernel Support Vector Classifier performs classification.
5. Class balancing is applied using `class_weight="balanced"`.

This approach evaluates whether deep feature representations combined with SVC can provide better classification performance.

---

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Deep learning |
| DenseNet121 | Transfer learning and feature extraction |
| OpenCV | Image processing and CLAHE |
| Scikit-learn | SVC and evaluation metrics |
| NumPy | Numerical operations |
| Pandas | Dataset management |
| Matplotlib | Visualization |
| Seaborn | Evaluation plots |

---

## 6. Experimental Results

Both models were evaluated on the combined held-out test set containing 3,783 images.

### Overall Model Comparison

| Evaluation Metric | DenseNet121 CNN | DenseNet121 + SVC |
|---|---:|---:|
| Accuracy | 60.90% | **90.33%** |
| Macro Precision | 70.82% | **89.61%** |
| Macro Recall | 62.68% | **92.44%** |
| Macro F1-Score | 59.36% | **90.83%** |
| Macro ROC-AUC | 92.91% | **98.42%** |

### SVC Classification Performance

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| COVID | 0.94 | 0.95 | 0.94 |
| Lung Opacity | 0.87 | 0.90 | 0.88 |
| Normal | 0.94 | 0.86 | 0.90 |
| Pneumonia | 0.84 | 0.99 | 0.91 |

The DenseNet121 + SVC pipeline achieved higher overall performance than the CNN classifier in this experiment.

**Important observation:** Source-wise evaluation showed weaker performance on the separate Kaggle pneumonia dataset, particularly for Normal-class recall. This indicates that generalization across different data sources requires further investigation.

---

## 7. Project Structure

```text
aiRadiologyAssistant/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── datasets/
│   ├── COVID-19_Radiography_Dataset/
│   └── chest_xray/
│
└── Radiology_AI_Results/
    ├── model_comparison.png
    ├── dataset_distribution.png
    ├── confusion_matrix.png
    ├── roc_curves.png
    ├── classification_report.csv
    └── evaluation_results/
```

Note: Dataset files, trained model weights, caches and generated result files are excluded from the Git repository.

---

## 8. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/mohdZaid103/medAi-nexus.git
cd medAi-nexus
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download the Datasets

Download both datasets from their respective Kaggle sources and arrange them according to the directory structure expected by the application.

### Step 5: Run the Project

```powershell
python main.py --covid-root "PATH_TO_COVID_DATASET" --kaggle-root "PATH_TO_CHEST_XRAY_DATASET" --image-size 224 --batch-size 32 --epochs 5
```

Replace the paths with the actual locations of your downloaded datasets.

---

## 9. Evaluation Metrics

The project evaluates model performance using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- ROC-AUC
- Confusion Matrix
- Class-wise Classification Report

Source-wise evaluation is also performed to examine model behavior across the two datasets.

---

## 10. Limitations and Future Improvements

### Current Limitations

- Experiments were conducted using CPU-based computation.
- CNN training was limited to five epochs.
- The DenseNet121 backbone was frozen during the reported CNN experiment.
- Patient-level separation and independent clinical validation have not been established.
- Performance varies across dataset sources.
- The current system is not clinically validated.

### Future Scope

- Fine-tuning pretrained DenseNet121 layers.
- Hyperparameter optimization for SVC.
- More extensive data augmentation experiments.
- Patient-level dataset splitting.
- External dataset validation.
- Model explainability using Grad-CAM.
- Deployment through a web-based interface.
- Integration with a broader healthcare decision-support workflow.

---

## 11. Disclaimer

This project is developed for educational and research purposes only.

It is not a clinically validated diagnostic tool and should not be used for independent medical diagnosis or treatment decisions. All predictions require interpretation by qualified healthcare professionals.

---

## 12. Author

**Mohd Zaid**

GitHub: https://github.com/mohdZaid103

Project Repository: https://github.com/mohdZaid103/medAi-nexus

---

## 13. Acknowledgements

- COVID-19 Radiography Database contributors.
- Chest X-Ray Images (Pneumonia) dataset contributors.
- TensorFlow and Keras.
- Scikit-learn.
- OpenCV community.
