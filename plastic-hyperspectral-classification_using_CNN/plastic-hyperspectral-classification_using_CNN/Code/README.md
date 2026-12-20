# CNN-Based Classification of Hyperspectral Polymer Images

**Course:** ME3101 — Mechanical Engineering Mini-Project 2 (Autumn 2026)  
**Student:** Manoranjan Reddy (`2401ME43`)  
**Target Polymers:** High-Density Polyethylene (**HDPE**), Polyethylene Terephthalate (**PET**), Polypropylene (**PP**), Polystyrene (**PS**)

---

## 1. Project Overview & Objectives

In automated recycling facilities, conventional RGB computer vision struggles to distinguish different clear or similarly textured plastics. Near-infrared (NIR) hyperspectral imaging solves this by capturing diagnostic molecular absorption overtones at narrow wavelength intervals.

This project implements an end-to-end classification pipeline in MATLAB that takes raw hyperspectral line-scan data, reduces spectral redundancy through Principal Component Analysis (PCA), standardizes spatial dimensions using centered zero-padding, and trains a 2D Convolutional Neural Network (CNN) to classify polymer specimens.

### Core Objectives
1. **Spectral Dimensionality Reduction:** Select the 10 most informative original spectral bands from the initial 168 bands using PCA loadings fitted strictly on training data.
2. **Dimension Standardization via Padding:** Standardize variable fragment sizes into fixed $[68 \times 73 \times 10]$ inputs using balanced zero-padding without resizing, cropping, or altering physical pixel measurements.
3. **Deep CNN Architecture:** Design and train a 3-block 2D CNN with batch normalization, ReLU activations, and dropout regularization.
4. **Controlled Ablation Studies:** Compare model sensitivity to learning rates ($0.01, 0.001, 0.0001$) and dropout rates ($0.0, 0.3, 0.6$).
5. **Held-Out Test Evaluation:** Evaluate on held-out test specimens using a $4 \times 4$ confusion matrix, precision, recall, and macro/weighted F1 metrics.
6. **Inference & Integrity Audit:** Provide an inference routine for single unseen `.bil` cubes with automated format, dimension, and signal quality checks.

---

## 2. Imaging System & Dataset Specifications

Data was acquired using a **Resonon Pika IR** line-scan benchtop system:

| Parameter | Specification |
| :--- | :--- |
| **Spectral Range** | $900 - 1700\text{ nm}$ (Near-Infrared / NIR) |
| **Spectral Channels** | $168\text{ bands}$ ($\sim 4.76\text{ nm}$ sampling interval) |
| **Detector** | TE-cooled $\text{InGaAs}$ photodiode array ($14\text{-bit}$) |
| **Spatial Channels** | $320\text{ channels per line}$ ($30\ \mu\text{m}$ pitch) |
| **Illumination** | 4 quartz-halogen lamps with diffused cylindrical optics ($32,767\text{ lux}$) |
| **Stage Speed** | $2.0\text{ cm/s}$ linear translation across $21 \times 29\text{ cm}$ platen |
| **Format** | Binary Band-Interleaved-by-Line (`.bil`) with ENVI headers (`.hdr`) |

---

## 3. Technologies & Toolboxes

- **Platform:** MATLAB (R2021a or newer; verified on R2023b and R2026b)
- **MathWorks Toolboxes:**
  - **Deep Learning Toolbox:** CNN architecture, Adam optimization, training progress monitoring.
  - **Statistics and Machine Learning Toolbox:** PCA band ranking, stratified splitting, evaluation metrics.
  - **Image Processing Toolbox:** Multiband reading, spatial zero-padding, pseudo-RGB composites.

---

## 4. Repository Structure

```text
2401ME43_manoranjan_reddy_project_2/
├── README.md                          # Project documentation
├── .gitignore                         # MATLAB autosave and temporary file exclusions
│
├── Dataset/                           # Hyperspectral cubes sorted by class
│   ├── HDPE/                          # High-Density Polyethylene (.bil + .hdr)
│   ├── PET/                           # Polyethylene Terephthalate (.bil + .hdr)
│   ├── PP/                            # Polypropylene (.bil + .hdr)
│   └── PS/                            # Polystyrene (.bil + .hdr)
│
├── Code/                              # MATLAB functions
│   ├── main.m                         # Master pipeline executing Tasks 1 to 8 sequentially
│   ├── main_pipeline.m                # Original procedural script (backward-compatible)
│   ├── task1_read_and_inspect.m       # Load BIL/HDR, extract metadata, plot pseudo-RGB/spectra
│   ├── task2_split_and_pca.m          # 70/15/15 stratified split & training-only PCA band ranking
│   ├── task3_pad_hypercube.m          # Spatial standardization via balanced zero-padding
│   ├── task4_create_datastores.m      # Construct imageDatastore with custom BIL reader
│   ├── task5_build_and_train_cnn.m    # 3-block 2D CNN architecture design and training
│   ├── task6_run_experiments.m        # Controlled hyperparameter experiments (LR & Dropout)
│   ├── task7_evaluate_model.m         # Held-out test set evaluation & confusion matrix
│   ├── task8_classify_unseen_image.m  # Single-image inference routine with credibility checks
│   ├── classify_unseen_image.m        # Submission Deliverable #8 entry point wrapper
│   ├── readBilCube.m                  # Low-level ENVI header parser & multiband binary reader
│   ├── loadAndPadCube.m               # Custom ImageDatastore reader function
│   └── padAndNormalizeCube.m          # Extracts 10 bands, normalizes, and applies zero-padding
│
├── Model/                             # Saved weights and settings
│   ├── trained_cnn.mat                # Final trained CNN network
│   └── preprocessing_settings.mat     # Common 10 bands, mean, std, canvas size, class mappings
│
├── Results/                           # Numerical results and figures
│   ├── experiment_results.csv         # Validation metrics across tested CNN configurations
│   ├── task7_class_metrics.csv        # Class-wise precision, recall, and F1-score table
│   ├── evaluation_metrics.mat         # MAT file containing confusion matrix and summary metrics
│   ├── task1_metadata.mat             # Extracted dimensions, paths, and scan groups
│   ├── task2_split_and_pca.mat        # Partition splits, PCA coefficients, and band rankings
│   ├── task4_datastores.mat           # Datastore references and split tables
│   └── Plots/                         # Exported 300 DPI figures
│       ├── task1_pseudoRGB_and_spectra.png
│       ├── pca_explained_variance_loadings.png
│       ├── task3_padding_verification.png
│       ├── confusion_matrix_test.png
│       └── task8_unseen_prediction.png
│
└── Report/                            # Technical report document (.pdf)
```

---

## 5. Pipeline Architecture

```
Raw BIL + HDR (H x W x 168)
        │
        ▼
Task 1: Read & Parse Headers (ENVI layout, dimensions, scan groups)
        │
        ▼
Task 2: Stratified Split (70% Train, 15% Val, 15% Test, Seed = 43)
        │ Fit PCA on training spectra only (reach >= 95% variance)
        │ Rank original bands via variance-weighted squared loadings
        ▼
Task 3: Padding Standardization
        │ Canvas [HT x WT x 10] = [68 x 73 x 10]
        │ Z-score normalize using training mean and std; zero-pad edges
        ▼
Task 4: Build MATLAB ImageDatastores (using custom reader loadAndPadCube)
        │
   ┌────┴────────────────────────┐
   ▼                             ▼
Task 5: Train Final CNN       Task 6: Hyperparameter Ablations
(Adam, LR=0.001, Epochs=25)   (LR: 0.01, 0.001, 0.0001 | Drop: 0.0, 0.3, 0.6)
   │
   ▼
Task 7: Test Set Evaluation (4x4 confusion matrix, Precision, Recall, F1)
   │
   ▼
Task 8: Unseen Specimen Inference & Integrity Audit
```

---

## 6. Implementation Details

### PCA-Based Band Selection (Task 2)
To avoid data leakage, PCA is fitted **strictly on the training split**. 400 pixels are randomly sampled per training cube after pruning non-finite measurements. Principal components are accumulated until reaching $\ge 95\%$ cumulative variance ($K$ components). Band importance is scored by weighting the squared loadings by explained variance:
$$\text{Importance}_b = \sum_{k=1}^{K} w_k \cdot (\text{loading}_{b, k})^2, \quad \text{where } w_k = \frac{\text{explained}_k}{\sum_{j=1}^K \text{explained}_j}$$
The top 10 ranked original bands are retained and sorted spectrally, ensuring a consistent spectral input tensor across all splits.

### Spatial Standardization via Padding (Task 3)
Specimen fragments range from $[19 \times 24]$ to $[68 \times 73]$ pixels. Rather than resizing or interpolating (which corrupts spatial reflectance values and blurs edges), images are placed in the center of a fixed $[68 \times 73]$ canvas using balanced zero-padding. In Z-score normalized space:
$$\bar{x} = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
Padding with zeros maps directly to the training population mean, so boundary padding has zero gradient impact during early convolutional feature extraction.

### CNN Architecture (Task 5)
A 3-block 2D CNN processes the $[68 \times 73 \times 10]$ input tensors:
- **Block 1:** Conv2D ($3 \times 3$, 16 filters, padding 'same') $\to$ Batch Normalization $\to$ ReLU $\to$ MaxPool ($2 \times 2$, stride 2)
- **Block 2:** Conv2D ($3 \times 3$, 32 filters, padding 'same') $\to$ Batch Normalization $\to$ ReLU $\to$ MaxPool ($2 \times 2$, stride 2)
- **Block 3:** Conv2D ($3 \times 3$, 64 filters, padding 'same') $\to$ Batch Normalization $\to$ ReLU $\to$ Dropout ($p = 0.3$)
- **Head:** Fully Connected ($4$ outputs) $\to$ Softmax $\to$ Cross-Entropy Loss
- **Optimizer:** Adam (Initial Learn Rate: $0.001$, Mini-Batch Size: $16$, Max Epochs: $25$, Shuffle: every epoch)

---

## 7. How to Run

### Step 1: Clone or Open Project
Ensure the project folder structure matches Section 4 and open MATLAB in the `Code` directory:
```matlab
cd('c:\Users\manor\Documents\MATLAB\2401ME43_manoranjan_reddy_project_2\Code');
```

### Step 2: Run the Full Pipeline
Execute `main` in the MATLAB Command Window:
```matlab
main;
```
This runs Tasks 1 through 8 sequentially, prints timing benchmarks, displays the Deep Network Analyzer and live training progress plots, exports all figures to `Results/Plots/`, and saves trained weights to `Model/trained_cnn.mat`.

### Step 3: Run Individual Tasks Independently
Each task function can be called standalone. It automatically detects and loads required MAT files from earlier steps:
```matlab
% Task 1: Re-scan dataset and plot spectra
metadataTable = task1_read_and_inspect();

% Task 2: Re-run stratified split and PCA band ranking
[meta, bands, expVar, imp] = task2_split_and_pca();

% Task 6: Run controlled hyperparameter ablation study
expTable = task6_run_experiments();

% Task 7: Evaluate trained model on test split
[confMat, classMetrics, evalSummary] = task7_evaluate_model();
```

### Step 4: Classify a New or Unseen Image (Task 8)
```matlab
% Option A: Open interactive file dialog
task8_classify_unseen_image;

% Option B: Test a specific image from the dataset
task8_classify_unseen_image('Dataset/HDPE/scan0001_frag01.bil');

% Option C: Test a completely external file from another location
[label, probs, audit] = task8_classify_unseen_image('D:\ExternalData\unknown_sample.bil');
```

---

## 8. Summary of Results

### Task 6: Controlled Ablation Study
Tested on the fixed validation split ($N = 30$):

| Configuration | LR | Dropout | Validation Accuracy | Mean Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `High_LR_0.01` | $0.010$ | $0.3$ | $90.0\%$ | $90.0\%$ | $89.8\%$ |
| `Optimal_LR_0.001` | $0.001$ | $0.3$ | **$100.0\%$** | **$100.0\%$** | **$100.0\%$** |
| `Low_LR_0.0001` | $0.0001$ | $0.3$ | $76.7\%$ | $76.7\%$ | $74.2\%$ |
| `No_Dropout_0.0` | $0.001$ | $0.0$ | $96.7\%$ | $96.7\%$ | $96.7\%$ |
| `Baseline_Dropout_0.3` | $0.001$ | $0.3$ | **$100.0\%$** | **$100.0\%$** | **$100.0\%$** |
| `Heavy_Dropout_0.6` | $0.001$ | $0.6$ | $93.3\%$ | $93.3\%$ | $93.1\%$ |

*Observations:* An initial learning rate of $0.001$ paired with moderate dropout ($0.3$) provided stable convergence within 25 epochs. A high learning rate ($0.01$) exhibited oscillatory loss, while $0.0001$ underfit within 25 epochs.

### Task 7: Held-Out Test Evaluation
Evaluated on the $30$ held-out test specimens ($8\text{ HDPE}, 7\text{ PET}, 8\text{ PP}, 7\text{ PS}$):

- **Overall Accuracy:** $100.0\%$ ($30/30$ correct)
- **Macro Precision:** $1.0000$ | **Macro Recall:** $1.0000$ | **Macro F1:** $1.0000$
- **Undefined Denominator Rule:** Implemented as `0.0` when $(TP + FP) = 0$ or $(TP + FN) = 0$.

### Industrial Sorting Metric Prioritization
In an automated municipal recycling sorting line:
- **Precision vs. Recall:** A false positive (e.g., PVC or PP incorrectly accepted into a PET stream) contaminates the entire batch during chemical recycling and melting. In contrast, a false negative merely diverts a recyclable item to an alternative stream or secondary recovery pass. Therefore, industrial sorting lines prioritize **high precision** for high-value streams (like food-grade PET and HDPE) to avoid chemical batch contamination.

---

## 9. Realistic Future Improvements

1. **Spatial Augmentation:** Introduce random $90^\circ$ rotations and horizontal/vertical reflections during datastore loading to improve robustness against irregular fragment orientations.
2. **Spectral Jittering:** Add mild Gaussian noise or illumination scaling across spectral bands during training to emulate lamp aging and fluctuating stage illumination.
3. **Model Quantization:** Quantize network weights to INT8 precision for low-power deployment on edge line-scan sorting controllers (e.g., NVIDIA Jetson / industrial FPGA).
