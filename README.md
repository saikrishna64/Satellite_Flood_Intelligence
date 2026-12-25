# Multi-Modal Satellite Intelligence: SAR + Optical Fusion for Flood-Water Segmentation

<div align="center">
  <h3>Satellite Image Segmentation Using Sentinel-1 SAR and Sentinel-2 Optical Data</h3>
  <p>
    A comparative deep learning study of SAR-only, Optical-only, and
    SAR + Optical Fusion models for water segmentation.
  </p>
  <p>
    <strong>Python | PyTorch | U-Net | Computer Vision | Remote Sensing | Geospatial AI</strong>
  </p>
</div>

---

## 1. Project Overview

Flood monitoring using satellite imagery is challenging because different satellite sensors have different strengths and limitations.

- <strong>Optical satellite imagery</strong> provides detailed information about land cover, vegetation, and surface reflectance. However, clouds and atmospheric conditions can obstruct observations.
- <strong>Synthetic Aperture Radar (SAR)</strong> uses radar signals and can collect observations during cloudy conditions and at night. However, SAR images can contain speckle noise and may have difficulty distinguishing water from certain other surfaces.

This project investigates whether combining these two complementary satellite data sources improves water segmentation performance.

Three U-Net models are developed and evaluated:

1. <strong>SAR-only:</strong> Uses two Sentinel-1 SAR bands.
2. <strong>Optical-only:</strong> Uses 13 Sentinel-2 spectral bands.
3. <strong>SAR + Optical Fusion:</strong> Combines both modalities into a 15-channel input.

All three models are evaluated on the same held-out test split.

### Key Results

| Model | Precision | Recall | Dice | IoU |
|---|---:|---:|---:|---:|
| SAR-only | 0.8584 | 0.5019 | 0.6334 | 0.4635 |
| Optical-only | 0.7693 | **0.9215** | 0.8385 | 0.7220 |
| **SAR + Optical Fusion** | **0.8749** | 0.8731 | **0.8740** | **0.7761** |

The fusion model achieved the best overall test-set Dice score and IoU.

Compared with optical-only, fusion achieved approximately:
- 3.55 percentage points higher Dice.
- 5.42 percentage points higher IoU.
- 54.8% fewer false-positive pixels.

Optical-only retained the highest recall.

---

## 2. Problem Statement

Water segmentation from satellite imagery is an important component of flood assessment and surface-water monitoring.

However, relying on a single satellite modality introduces limitations:

- Optical imagery can be affected by cloud cover.
- SAR imagery can contain noise and surface-related ambiguities.
- A single modality may not provide enough information for reliable water identification across different geographical conditions.

### Project Objective

Develop and compare deep learning models that identify water pixels from satellite imagery and investigate whether combining SAR and optical information improves segmentation performance.

### Research Questions

1. How well can SAR imagery perform independently for water segmentation?
2. How well can optical imagery perform independently?
3. Does combining SAR and optical imagery improve segmentation performance?
4. How does model performance vary across geographical groups?
5. What are the precision-recall trade-offs for each modality?

---

## 3. Dataset: Sen1Floods11

This project uses the <strong>Sen1Floods11 v1.1 dataset</strong>, which contains Sentinel-1 SAR imagery, Sentinel-2 optical imagery, and manually labelled water masks associated with flood events.

### Input Data

<strong>Sentinel-1 SAR</strong>
- VV polarization
- VH polarization

<strong>Sentinel-2 Optical</strong>
- 13 spectral bands

<strong>Ground Truth</strong>
- Manually labelled water masks
- Water pixels: `1`
- Non-water pixels: `0`
- Invalid or ignored pixels: `-1`

### Dataset Splits

The official hand-labelled dataset splits were used.

| Split | Number of Image Chips |
|---|---:|
| Training | 252 |
| Validation | 89 |
| Testing | 90 |
| **Total** | **431** |

Each image chip has a spatial resolution of 512 × 512 pixels.

### Dataset Validity

The training split contained approximately:

- 9.51% water pixels among valid labelled pixels.
- 90.49% non-water pixels among valid labelled pixels.
- 13.26% invalid pixels among all label pixels.

One fully invalid training chip was excluded. Valid chips containing no water were retained as negative examples.

<strong>Important:</strong> The labels represent water/non-water classes. They do not necessarily identify newly flooded areas relative to a pre-flood baseline.

### Dataset Source

- Dataset: <a href="https://github.com/cloudtostreet/Sen1Floods11" target="_blank">Sen1Floods11 GitHub Repository</a>
- Dataset storage: `gs://sen1floods11/v1.1/`

The dataset is not included in this project repository. Users must obtain access separately.

---

## 4. Understanding the Satellite Inputs

### 4.1 Sentinel-1 SAR Imagery

SAR is an active remote-sensing technology. It transmits radar signals and measures the returned signal.

Unlike optical imagery, SAR does not depend on reflected sunlight and can operate during cloudy conditions and at night.

The two input channels used in this project are:

- VV: Vertical transmit, vertical receive polarization.
- VH: Vertical transmit, horizontal receive polarization.

<div align="center">
  <img src="results/figures/readme/01_sentinel1_sar_vv_vh.png" alt="Sentinel-1 SAR VV and VH visualization" width="85%">
  <p><em>Sentinel-1 SAR VV and VH polarization bands.</em></p>
</div>

### 4.2 Sentinel-2 Optical Imagery

Sentinel-2 captures reflected sunlight across 13 spectral bands.

These bands provide information about surface reflectance, vegetation, water, and other land-cover characteristics.

All 13 bands were used for model training.

For visualization, a true-colour RGB composite was generated using:

- Red: Band 4
- Green: Band 3
- Blue: Band 2

<div align="center">
  <img src="results/figures/readme/02_sentinel2_optical_rgb.png" alt="Sentinel-2 optical RGB image" width="85%">
  <p><em>Sentinel-2 true-colour RGB composite.</em></p>
</div>

### 4.3 Ground Truth Water Mask

The manually labelled masks provide the reference against which model predictions are evaluated.

- White: Water
- Black: Non-water
- Invalid pixels are excluded from evaluation.

<div align="center">
  <img src="results/figures/readme/03_ground_truth_water_mask.png" alt="Ground truth water segmentation mask" width="85%">
  <p><em>Ground truth water mask used for supervised segmentation.</em></p>
</div>

---

## 5. Data Preprocessing

The following preprocessing steps were applied before model training.

### 5.1 Image Alignment

SAR, optical, and label rasters were checked for spatial compatibility.

The inspected sample had matching:

- Coordinate reference system
- Spatial transform
- Geographic bounds
- Image dimensions

### 5.2 SAR Preprocessing

- Loaded VV and VH polarization bands.
- Checked invalid and non-finite pixels.
- Calculated normalization statistics using training data only.
- Applied per-band standardization.

### 5.3 Optical Preprocessing

- Loaded all 13 Sentinel-2 bands.
- Converted scaled reflectance values by dividing by 10,000.
- Identified invalid optical pixels.
- Calculated per-band mean and standard deviation using training data only.
- Applied per-band standardization.

### 5.4 Label Preprocessing

| Original Value | Meaning |
|---|---|
| -1 | Invalid / Ignore |
| 0 | Non-water |
| 1 | Water |

Invalid pixels were excluded from training loss and evaluation metrics.

### 5.5 Validity Masks

Separate validity masks were maintained for SAR, optical imagery, and ground-truth labels.

For model training:

- SAR-only: Valid labels and valid SAR pixels.
- Optical-only: Valid labels and valid optical pixels.
- Fusion: Valid labels, valid SAR pixels, and valid optical pixels.

For fair comparison, test metrics were calculated on the common valid pixel region shared by all three modalities.

### 5.6 Class Imbalance

Water pixels represent a relatively small proportion of the valid training pixels.

To address this imbalance, the training objective combines:

- Binary Cross-Entropy with logits and positive-class weighting.
- Dice loss.

The two loss components were combined with equal weighting.

---

## 6. Model Architecture

### U-Net

All three experiments use a U-Net architecture for semantic segmentation.

U-Net is an encoder-decoder convolutional neural network with skip connections.

<strong>Encoder:</strong> Extracts progressively higher-level spatial features using convolutional blocks and downsampling.

<strong>Bottleneck:</strong> Captures deeper contextual information.

<strong>Decoder:</strong> Gradually reconstructs spatial resolution using upsampling and convolutional blocks.

<strong>Skip Connections:</strong> Transfer spatial information from encoder layers to corresponding decoder layers, helping preserve details during segmentation.

### Model Configurations

| Model | Input Channels | Output Channels |
|---|---:|---:|
| SAR-only U-Net | 2 | 1 |
| Optical-only U-Net | 13 | 1 |
| SAR + Optical Fusion U-Net | 15 | 1 |

All three models use the same base architecture and base channel configuration.

### Multi-Modal Fusion

The fusion model combines the two SAR channels and 13 optical channels along the channel dimension.

The resulting 15-channel input is passed through a single U-Net model.

This is an <strong>early-fusion approach</strong>. The model learns features from both modalities jointly from the beginning of the network.

---

## 7. Experimental Setup

Three separate experiments were conducted.

| Experiment | Input | Purpose |
|---|---|---|
| Experiment 1 | SAR (2 channels) | Establish SAR-only performance |
| Experiment 2 | Optical (13 channels) | Establish optical-only performance |
| Experiment 3 | SAR + Optical (15 channels) | Evaluate multi-modal fusion |

### Training Configuration

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Architecture | U-Net |
| Base channels | 16 |
| Epochs | 10 per model |
| Batch size | 2 |
| Loss | Weighted BCE + Dice Loss |
| Hardware | Google Colab NVIDIA Tesla T4 GPU |

The best validation checkpoint was retained for each model.

### Threshold Selection

The models output pixel-wise probabilities. A threshold converts these probabilities into binary water/non-water predictions.

Thresholds were selected using the validation split and frozen before test evaluation.

| Model | Selected Threshold |
|---|---:|
| SAR-only | 0.85 |
| Optical-only | 0.70 |
| SAR + Optical Fusion | 0.75 |

The test set was not used to tune these thresholds.

---

## 8. Evaluation Metrics

Accuracy alone can be misleading because the dataset contains substantially more non-water pixels than water pixels.

The following metrics were used.

### Precision

Measures how many predicted water pixels are actually water.

`Precision = TP / (TP + FP)`

### Recall

Measures how many actual water pixels were correctly identified.

`Recall = TP / (TP + FN)`

### Dice Score

Measures the overlap between the predicted water mask and the ground-truth mask.

`Dice = 2TP / (2TP + FP + FN)`

### Intersection over Union (IoU)

Measures the intersection between predicted and ground-truth water regions relative to their union.

`IoU = TP / (TP + FP + FN)`

Where:

- TP: True Positives
- FP: False Positives
- FN: False Negatives
- TN: True Negatives

---

## 9. Test Results and Model Comparison

The following results were obtained on the official held-out test split.

### 9.1 Overall Performance

| Metric | SAR-only | Optical-only | SAR + Optical Fusion |
|---|---:|---:|---:|
| Precision | 0.8584 | 0.7693 | **0.8749** |
| Recall | 0.5019 | **0.9215** | 0.8731 |
| Dice | 0.6334 | 0.8385 | **0.8740** |
| IoU | 0.4635 | 0.7220 | **0.7761** |

<div align="center">
  <img src="results/figures/readme/05_overall_model_performance.png" alt="Overall model performance comparison" width="95%">
  <p><em>Comparison of precision, recall, Dice, and IoU across the three models.</em></p>
</div>

### 9.2 Interpretation

<strong>SAR-only</strong>

The SAR-only model achieved relatively high precision but considerably lower recall. It missed a larger proportion of actual water pixels.

<strong>Optical-only</strong>

The optical-only model achieved the highest recall. It identified most actual water pixels but also generated more false-positive predictions.

<strong>SAR + Optical Fusion</strong>

The fusion model achieved the best overall precision, Dice score, and IoU.

Compared with optical-only, fusion produced:

- 380,815 fewer false positives.
- 121,799 more false negatives.
- Approximately 54.8% fewer false positives.
- Approximately 3.55 percentage points higher Dice.
- Approximately 5.42 percentage points higher IoU.

This suggests that combining SAR and optical information helped reduce false water detections while maintaining relatively high recall.

The fusion model did not achieve the highest recall. Optical-only remained better on that metric.

### 9.3 Prediction Comparison

<div align="center">
  <img src="results/figures/readme/04_model_prediction_comparison.png" alt="Ground truth and model prediction comparison" width="95%">
  <p><em>Visual comparison of ground truth and predictions from SAR-only, optical-only, and fusion models.</em></p>
</div>

---

## 10. Geographical Performance Analysis

To investigate how the models behave across different geographical areas, test-set performance was grouped by the location prefix in the dataset filenames.

The analysis covered 10 geographical groups:

- Ghana
- India
- Mekong
- Nigeria
- Pakistan
- Paraguay
- Somalia
- Spain
- Sri-Lanka
- USA

### Location-wise Dice Comparison

<div align="center">
  <img src="results/figures/readme/06_location_wise_dice_comparison.png" alt="Location-wise Dice comparison" width="95%">
  <p><em>Dice score comparison across the 10 geographical groups.</em></p>
</div>

### Key Observations

- Fusion achieved a higher Dice score than optical-only in 6 out of 10 geographical groups.
- Optical-only performed better in Ghana, Mekong, Nigeria, and Somalia.
- The largest fusion improvements over optical-only were observed in Paraguay, Spain, and Pakistan.
- Performance varied considerably across geographical groups.

This analysis shows that the benefit of multi-modal fusion is not uniform across all locations.

<strong>Note:</strong> These groups are based on geographical filename prefixes. They should not be interpreted as verified independent flood events. The reported metrics are aggregated over valid pixels within each group, rather than being an equal-weight average of individual image scores.

---

## 11. Error Analysis

A representative test image was selected to examine the prediction errors made by the three models.

The error maps use the following categories:

| Colour | Meaning |
|---|---|
| Black | True Negative |
| Green | True Positive |
| Red | False Positive |
| Blue | False Negative |
| Grey | Invalid Pixel |

<div align="center">
  <img src="results/figures/readme/07_fusion_false_positive_negative_analysis.png" alt="False positive and false negative error analysis" width="95%">
  <p><em>Error-map comparison for a representative test image.</em></p>
</div>

### What the Error Analysis Shows

- False positives represent non-water pixels incorrectly classified as water.
- False negatives represent actual water pixels missed by the model.
- The three models exhibit different error patterns.
- Fusion can reduce false-positive predictions compared with optical-only, but this may come with some increase in false negatives.

The displayed error map is from one representative test image. It is illustrative and should not be interpreted as the overall test-set result.

---

## 12. Model Complexity and Inference Performance

The three models were also compared in terms of model size and inference performance.

| Model | Parameters | Checkpoint Size | Inference Time | Throughput |
|---|---:|---:|---:|---:|
| SAR-only | 1.942M | 22.30 MB | 13.54 ms | 73.87 images/s |
| Optical-only | 1.944M | 22.32 MB | 13.47 ms | 74.22 images/s |
| Fusion | 1.944M | 22.33 MB | 14.08 ms | 71.01 images/s |

### Observations

- All three models have approximately 1.94 million parameters.
- The fusion model has a slightly higher inference time.
- Fusion inference was approximately 4.5% slower than optical-only in this benchmark.
- Peak allocated GPU memory during the measured batch-size-one inference was approximately 356.21 MB for each model.

<strong>Benchmark conditions:</strong> NVIDIA Tesla T4 GPU, batch size 1, with warm-up iterations and repeated model inference.

These measurements represent model inference, not the complete data-processing pipeline. They exclude data loading, preprocessing, and GeoTIFF export time. GPU memory measurements are for the stated inference setup, not training memory requirements.

---

## 13. Prediction Outputs

The project generates pixel-level water predictions for the test imagery.

Predictions from all three models are stored as GeoTIFF files.

```text
geotiff_predictions/
├── sar_only/
├── optical_only/
└── fusion/
```

Each model has predictions corresponding to the 90 test image chips.

The GeoTIFF outputs preserve geospatial raster information, allowing predictions to be inspected in GIS software.

---

## 14. Project Structure

```text
Satellite_Flood_Intelligence/
│
├── README.md
├── SAR+Optical Image.ipynb
│
├── checkpoints/
│   ├── sar_unet_best.pth
│   ├── optical_unet_best.pth
│   └── fusion_unet_best.pth
│
├── results/
│   ├── normalization_stats.npz
│   ├── test_model_comparison.csv
│   ├── location_wise_comparison.csv
│   ├── location_wise_metrics.csv
│   ├── fusion_vs_optical_location_comparison.csv
│   ├── model_performance.csv
│   ├── model_memory.csv
│   │
│   └── figures/
│       ├── test_sample_01_comparison.png
│       ├── fusion_wins.png
│       ├── optical_wins.png
│       ├── negative_sample_ghana.png
│       ├── optical_wins_pakistan_70625.png
│       ├── hardest_positive_water_pakistan.png
│       ├── per_image_optical_fusion_dice.csv
│       ├── representative_sample_error_analysis.csv
│       │
│       └── readme/
│           ├── 01_sentinel1_sar_vv_vh.png
│           ├── 02_sentinel2_optical_rgb.png
│           ├── 03_ground_truth_water_mask.png
│           ├── 04_model_prediction_comparison.png
│           ├── 05_overall_model_performance.png
│           ├── 06_location_wise_dice_comparison.png
│           └── 07_fusion_false_positive_negative_analysis.png
│
└── geotiff_predictions/
    ├── sar_only/
    ├── optical_only/
    └── fusion/
```

The dataset itself is not included in this repository. Model checkpoints and generated outputs can also be hosted separately if repository size becomes an issue.

---

## 15. Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Computer Vision | Rasterio, NumPy |
| Data Processing | Pandas |
| Visualization | Matplotlib |
| Geospatial Data | GeoTIFF, CRS, Raster Processing |
| Model Architecture | U-Net |
| Satellite Data | Sentinel-1 SAR, Sentinel-2 Optical |
| Development Environment | Google Colab, Google Drive |
| Hardware | NVIDIA Tesla T4 GPU |

---

## 16. How to Run the Project

This project was developed using <strong>Google Colab and Google Drive</strong>. You do not need a local GPU or a high-performance computer to run it.

There are two ways to use this project:

1. <strong>Run inference using pre-trained models:</strong> Load saved model checkpoints and generate water-segmentation predictions.
2. <strong>Reproduce the experiments:</strong> Prepare the dataset, train all three models, evaluate their performance, and generate prediction outputs.

### 16.1 Prerequisites

Before running the project, you need:

- A Google account.
- Access to Google Colab.
- Google Drive for storing checkpoints and results.
- Access to the Sen1Floods11 dataset.
- GPU runtime recommended for model training.

### 16.2 Open the Notebook

1. Clone or download this GitHub repository.
2. Open <a href="https://colab.research.google.com/" target="_blank">Google Colab</a>.
3. Select **File → Upload notebook**.
4. Upload `SAR+Optical Image.ipynb`.
5. Select **Runtime → Change runtime type**.
6. Choose T4 GPU or another available GPU.

A GPU is recommended for training. CPU execution may be considerably slower.

### 16.3 Connect Google Drive

The project uses Google Drive to store model checkpoints, normalization statistics, and generated results.

Run the following code in a Colab cell:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Authorize access when prompted.

Create the project directory:

```python
import os

PROJECT_DIR = "/content/drive/MyDrive/Satellite_Flood_Intelligence"

os.makedirs(PROJECT_DIR, exist_ok=True)
os.makedirs(f"{PROJECT_DIR}/checkpoints", exist_ok=True)
os.makedirs(f"{PROJECT_DIR}/results", exist_ok=True)
os.makedirs(f"{PROJECT_DIR}/results/figures", exist_ok=True)
os.makedirs(f"{PROJECT_DIR}/geotiff_predictions", exist_ok=True)
```

### 16.4 Install Dependencies

Install the required Python libraries:

```python
!pip install rasterio numpy pandas matplotlib tqdm torch
```

Import the required packages:

```python
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
```

The notebook contains the remaining project-specific imports and model definitions.

### 16.5 Obtain the Dataset

Download or access the Sen1Floods11 v1.1 dataset.

Dataset location:

```text
gs://sen1floods11/v1.1/
```

Required hand-labelled data directories:

```text
data/
└── flood_events/
    └── HandLabeled/
        ├── S1Hand/
        ├── S2Hand/
        └── LabelHand/
```

Official split files:

```text
splits/
└── flood_handlabeled/
    ├── flood_train_data.csv
    ├── flood_valid_data.csv
    └── flood_test_data.csv
```

The original dataset is not included in this GitHub repository. Users must obtain access to the dataset and configure the download paths in the notebook.

For this implementation, the data is prepared in the Colab working directory:

```text
/content/sar_project/
├── train_s1/
├── train_s2/
├── train_labels/
├── valid_s1/
├── valid_s2/
├── valid_labels/
├── test_s1/
├── test_s2/
└── test_labels/
```

The notebook contains the data-loading and preprocessing workflow. Run those cells before creating the PyTorch datasets.

### 16.6 Run the Complete Pipeline

Run the notebook cells in their intended order.

| Step | Workflow | Description |
|---|---|---|
| 1 | Dataset preparation | Load official dataset splits and satellite imagery. |
| 2 | Data inspection | Check image dimensions, geospatial alignment, and label values. |
| 3 | Data preprocessing | Handle invalid pixels and normalize SAR and optical bands. |
| 4 | Dataset creation | Prepare PyTorch datasets and data loaders. |
| 5 | Model definition | Define the U-Net architecture. |
| 6 | SAR-only training | Train the model using two SAR channels. |
| 7 | Optical-only training | Train the model using 13 optical channels. |
| 8 | Fusion training | Train the model using 15 combined channels. |
| 9 | Validation | Evaluate models and select prediction thresholds. |
| 10 | Test evaluation | Evaluate all three models on the held-out test split. |
| 11 | Error analysis | Generate prediction comparisons and error maps. |
| 12 | Performance analysis | Compare Dice, IoU, precision, recall, and inference performance. |
| 13 | GeoTIFF export | Save geospatial water-segmentation predictions. |

<strong>Important:</strong> Run the notebook from the beginning when reproducing the experiments. Later cells depend on variables, classes, and functions defined in earlier cells.

### 16.7 Run Inference Using Pre-trained Models

If you only want to use the trained models, you do not need to train them again.

The project contains these saved checkpoints:

```text
checkpoints/
├── sar_unet_best.pth
├── optical_unet_best.pth
└── fusion_unet_best.pth
```

You also need the saved normalization statistics:

```text
results/
└── normalization_stats.npz
```

Load the normalization statistics:

```python
stats = np.load(
    "/content/drive/MyDrive/Satellite_Flood_Intelligence/results/normalization_stats.npz"
)

s1_mean = stats["s1_mean"]
s1_std = stats["s1_std"]

s2_mean = stats["s2_mean"]
s2_std = stats["s2_std"]
```

Initialize the models using the same U-Net architecture:

```python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

sar_model = UNet(
    in_channels=2,
    out_channels=1,
    base_channels=16
).to(device)

optical_model = UNet(
    in_channels=13,
    out_channels=1,
    base_channels=16
).to(device)

fusion_model = UNet(
    in_channels=15,
    out_channels=1,
    base_channels=16
).to(device)
```

Load the trained checkpoints:

```python
from pathlib import Path

CHECKPOINT_DIR = Path(
    "/content/drive/MyDrive/Satellite_Flood_Intelligence/checkpoints"
)

models = {
    "sar_only": sar_model,
    "optical_only": optical_model,
    "fusion": fusion_model
}

checkpoint_files = {
    "sar_only": "sar_unet_best.pth",
    "optical_only": "optical_unet_best.pth",
    "fusion": "fusion_unet_best.pth"
}

for name, model in models.items():

    checkpoint = torch.load(
        CHECKPOINT_DIR / checkpoint_files[name],
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
```

After loading the models, prepare new satellite imagery using the same preprocessing and normalization procedure used during training.

Generate water probabilities and convert them into binary masks using the validation-selected thresholds:

| Model | Threshold |
|---|---:|
| SAR-only | 0.85 |
| Optical-only | 0.70 |
| SAR + Optical Fusion | 0.75 |

The model output represents pixel-wise water probabilities. The threshold determines whether each pixel is classified as water or non-water.

<strong>Note:</strong> The notebook's prediction and GeoTIFF export functions can be reused for inference. New input imagery must have compatible spatial alignment, band configuration, and preprocessing.

### 16.8 Expected Outputs

After running the complete workflow, the project generates:

<strong>Model checkpoints</strong>

```text
checkpoints/
├── sar_unet_best.pth
├── optical_unet_best.pth
└── fusion_unet_best.pth
```

<strong>Evaluation results</strong>

```text
results/
├── normalization_stats.npz
├── test_model_comparison.csv
├── location_wise_metrics.csv
├── fusion_vs_optical_location_comparison.csv
├── model_performance.csv
└── model_memory.csv
```

<strong>Visualizations</strong>

```text
results/figures/
```

<strong>GeoTIFF predictions</strong>

```text
geotiff_predictions/
├── sar_only/
├── optical_only/
└── fusion/
```

These outputs allow users to compare model performance, inspect segmentation errors, and view geospatial predictions in GIS software.

### 16.9 Reproducibility Notes

- The official Sen1Floods11 train, validation, and test splits are used.
- Normalization statistics are calculated using training data only.
- Prediction thresholds are selected using validation data.
- Test data is reserved for final evaluation.
- The same common valid pixel region is used when comparing the three models.
- Pre-trained checkpoints must be loaded using the same U-Net architecture used during training.

For reproducible results, use the same dataset version, splits, preprocessing, model configuration, and evaluation thresholds.

---

## 17. Limitations and Future Improvements

### Current Limitations

1. <strong>No temporal change detection:</strong> The project segments labelled water pixels. It does not compare pre-flood and post-flood images to identify newly inundated areas.
2. <strong>Limited training duration:</strong> Each model was trained for 10 epochs. More extensive training and hyperparameter tuning may improve results.
3. <strong>Geographical generalization:</strong> Location-wise analysis is useful, but it does not establish performance on completely unseen flood events or regions.
4. <strong>Optical data availability:</strong> Optical observations can be affected by clouds and other atmospheric conditions.
5. <strong>Fusion dependency:</strong> The current early-fusion model requires both SAR and optical inputs to be available and valid for its common evaluation region.
6. <strong>Architecture scope:</strong> Only a U-Net-based approach was evaluated. Other segmentation architectures and fusion strategies were not explored.

### Future Improvements

- Experiment with deeper U-Net architectures and attention-based segmentation models.
- Explore late fusion and feature-level fusion approaches.
- Evaluate transformer-based segmentation models.
- Introduce temporal pre-flood and post-flood imagery for actual flood-change detection.
- Evaluate generalization using independent geographical or event-based test splits.
- Explore cloud-robust and missing-modality learning.
- Improve geospatial post-processing and water-area estimation.
- Evaluate performance on larger and more diverse datasets.

---

## 18. Conclusion

This project investigated the use of Sentinel-1 SAR and Sentinel-2 optical satellite imagery for water segmentation using deep learning.

Three U-Net models were developed and compared: SAR-only, optical-only, and SAR + optical fusion.

The experimental results show that:

- SAR-only achieved relatively high precision but lower recall.
- Optical-only achieved the highest recall.
- SAR + optical fusion achieved the best overall Dice score, IoU, and precision.

The fusion model improved overall segmentation performance over the optical-only baseline on the held-out test set, although the improvement varied across geographical groups.

The results demonstrate the potential value of combining complementary satellite modalities for water segmentation.

<strong>The main contribution of this project is a comparative evaluation of SAR-only, optical-only, and early-fusion approaches under a common experimental and evaluation framework.</strong>

---

## Author

<strong>Kesana Sai Krishna</strong><br>
M.S. Data Science and Management<br>
IIT Ropar & IIM Amritsar

