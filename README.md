# plastic-hyperspectral-classification_using_CNN

## Results and Visualizations

## Results and Visualizations

### 1. Spectral Signatures
![Spectral Signatures](plastic-hyperspectral-classification_using_CNN/plastic-hyperspectral-classification_using_CNN/plastic-hyperspectral-classification_using_CNN/Results/Plots/task1_pseudoRGB_and_spectra.png)

### 2. Confusion Matrix
![Confusion Matrix](plastic-hyperspectral-classification_using_CNN/plastic-hyperspectral-classification_using_CNN/plastic-hyperspectral-classification_using_CNN/Results/Plots/confusion_matrix_test.png)

### 3. PCA Analysis
![PCA Analysis](plastic-hyperspectral-classification_using_CNN/plastic-hyperspectral-classification_using_CNN/plastic-hyperspectral-classification_using_CNN/Results/Plots/pca_explained_variance_loadings.png)

### 4. CNN Comparison
![CNN Comparison](plastic-hyperspectral-classification_using_CNN/plastic-hyperspectral-classification_using_CNN/plastic-hyperspectral-classification_using_CNN/Results/Plots/task6_CNN_comparison.png)

# Plastic Classification Using Hyperspectral Imaging and Convolutional Neural Networks (CNN)

## Project Overview

This project focuses on the classification of different plastic materials using hyperspectral imaging and deep learning techniques. The objective is to identify and distinguish four polymer types — **HDPE, PET, PP, and PS** — based on their spectral characteristics.

Hyperspectral imaging captures information across multiple wavelength bands, allowing materials to be identified using their unique spectral signatures. A Convolutional Neural Network (CNN) is developed to classify the plastic samples using their spectral and spatial information.

## Objectives

- Classify four different polymer materials: HDPE, PET, PP, and PS.
- Analyze hyperspectral data to identify material-specific spectral characteristics.
- Apply Principal Component Analysis (PCA) for dimensionality reduction.
- Develop a CNN model for automated plastic classification.
- Evaluate model performance using accuracy and confusion matrix.
- Compare different CNN configurations to study the effect of network architecture and dropout.

## Materials Classified

| Polymer | Full Form |
|---|---|
| HDPE | High-Density Polyethylene |
| PET | Polyethylene Terephthalate |
| PP | Polypropylene |
| PS | Polystyrene |

## Technologies Used

- MATLAB
- Convolutional Neural Networks (CNN)
- Principal Component Analysis (PCA)
- Hyperspectral Image Processing
- Data Preprocessing and Normalization
- Deep Learning and Classification

## Methodology

### 1. Hyperspectral Data Processing

The raw hyperspectral samples were processed to prepare them for CNN-based classification.

- Processed samples of four polymer categories.
- Standardized the input dimensions to **68 × 73 × 10**.
- Applied preprocessing and padding to obtain consistent input sizes.

### 2. Dimensionality Reduction Using PCA

Principal Component Analysis (PCA) was used to reduce the dimensionality of the hyperspectral data.

- Reduced the spectral information to 10 principal components.
- Retained the most significant variations in the hyperspectral data.
- Reduced input complexity while preserving important spectral information.

### 3. CNN Model Development

A Convolutional Neural Network was developed to classify the processed hyperspectral samples.

- Used spatial and spectral features for classification.
- Evaluated different CNN configurations.
- Compared network depth and dropout rates.
- Selected a model based on training and validation performance.

### 4. Model Evaluation

The model was evaluated using a held-out test dataset.

Evaluation methods included:

- Classification accuracy.
- Confusion matrix.
- Class-wise classification performance.
- Comparison of CNN configurations.

## Results and Visualizations

### 1. Hyperspectral Samples and Spectral Signatures

The following visualization shows representative samples and their corresponding spectral signatures for HDPE, PET, PP, and PS.

### 2. PCA Analysis

PCA was used to analyze the explained variance of the principal components and select 10 components for the CNN input.

### 3. CNN Classification Results

The model's held-out test confusion matrix showed the following classification results:

| Polymer | Correct Predictions |
|---|---:|
| HDPE | 8/8 |
| PET | 7/7 |
| PP | 8/8 |
| PS | 7/7 |
| **Overall** | **30/30** |

**Observed held-out test accuracy: 100%.**

Note: This result is based on the evaluated test samples and should not be interpreted as a guarantee of performance on unseen industrial samples.

### 4. CNN Architecture Comparison

Different CNN configurations were compared using training and validation accuracy to investigate the effects of network depth and dropout rate.

## Key Learning Outcomes

- Understanding hyperspectral imaging and its applications in material identification.
- Applying PCA for dimensionality reduction.
- Developing CNN-based classification models.
- Processing and analyzing multidimensional engineering data.
- Evaluating machine learning models using confusion matrices and accuracy metrics.
- Understanding the application of data analytics and machine learning in materials engineering.

## Applications

- Automated plastic material identification.
- Plastic waste sorting and recycling.
- Material characterization.
- Industrial quality inspection.
- Intelligent waste management systems.

## Project Structure

```text
Plastic-Hyperspectral-Classification/
│
├── model/
│   └── trained_cnn.mat
│
├── results/
│   ├── spectral_signatures.png
│   ├── confusion_matrix.png
│   ├── pca_analysis.png
│   └── cnn_comparison.png
│
├── preprocessing/
│
├── README.md
│
└── main.m
```

*The structure above is illustrative; adjust filenames to match the actual repository.*

## Conclusion

This project demonstrates the application of hyperspectral imaging, dimensionality reduction, and deep learning for identifying different plastic materials. By combining spectral information with CNN-based classification, the project explores a computational approach to polymer identification with potential applications in automated material sorting and recycling.

---

**Project Domain:** Mechanical Engineering | Materials Engineering | Data Analytics | Machine Learning

**Developed using:** MATLAB
