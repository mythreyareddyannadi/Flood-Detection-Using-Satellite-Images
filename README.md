# Flood Detection from Sentinel-2 Satellite Images

An end-to-end **Deep Learning & Geospatial Web Application** for detecting flood events from multispectral **Sentinel-2** satellite imagery using the **SEN12-FLOOD** dataset. It combines a TensorFlow/Keras classification pipeline (with custom 5-band CNN + transfer-learning backbones), **Grad-CAM** visual explainability, a **FastAPI** backend, and an interactive **React + Leaflet** web dashboard.

---

## Table of Contents
1. [Introduction & Problem Statement](#1-introduction--problem-statement)
2. [Dataset & Spectral Bands](#2-dataset--spectral-bands)
3. [Tech Stack](#3-tech-stack)
4. [System Architecture & Key Features](#4-system-architecture--key-features)
5. [Project Structure](#5-project-structure)
6. [Cloning & Local Setup (Windows / PowerShell)](#6-cloning--local-setup-windows--powershell)
7. [Running the Project](#7-running-the-project)
8. [Evaluation Metrics & Current Demo Baseline](#8-evaluation-metrics--current-demo-baseline)
9. [REST API Reference](#9-rest-api-reference)
10. [Dataset & License Attribution](#10-dataset--license-attribution)

---

## 1. Introduction & Problem Statement

Rapid identification of flooded regions during extreme weather events is critical for disaster response and damage assessment. Manual inspection of raw satellite imagery across large geographic areas is slow and error-prone.

This project automates **binary scene-level flood detection (`flood` vs. `no flood`)** directly from Sentinel-2 Level-2A GeoTIFF bands:
- Uses both visible (**RGB**) and **Near-Infrared (NIR)** bands alongside the **Normalized Difference Water Index (NDWI)** to separate surface water from land and vegetation.
- Enforces **site-disjoint dataset splitting** (`GroupShuffleSplit`) so images from the same geographic location never leak between training, validation, and test sets.
- Provides **Grad-CAM heatmaps** in a clean web interface so users can visually verify *which areas* of a satellite image drove the model's prediction.

---

## 2. Dataset & Spectral Bands

- **Source Dataset**: [ESA SEN12-FLOOD](https://source.coop/esa/sen12flood) (public Sentinel-2 Level-2A co-registered imagery & per-scene `label.geojson` labels covering 337 flood-prone locations across Africa, the Middle East, and Australia from December 2018 to May 2019).
- **Bands Used**:

| Band / Channel | Wavelength / Formula | Spatial Resolution | Role |
| --- | --- | --- | --- |
| `B04` (Red) | 665 nm | 10 m | Natural color, vegetation/soil contrast |
| `B03` (Green) | 560 nm | 10 m | Natural color, water reflectance |
| `B02` (Blue) | 490 nm | 10 m | Natural color |
| `B08` (NIR) | 842 nm | 10 m | Strong absorption by water (separates water from land) |
| `NDWI` *(computed)* | `(B03 − B08) / (B03 + B08)` | 10 m | 5th input channel for the custom CNN; surface-water index |

---

## 3. Tech Stack

### Machine Learning & Geospatial Processing
- **Python 3.12**
- **TensorFlow 2.18.1 / Keras 3** — CNN & transfer-learning models (`VGG16`, `ResNet50`, `EfficientNetB0`), Grad-CAM via `tf.GradientTape`
- **Rasterio 1.4.3** — GeoTIFF reading, CRS/transform validation, bilinear resampling to `128 × 128`
- **NumPy 2.0.2** — Reflectance normalization, percentile contrast stretching, NDWI computation
- **scikit-learn 1.6.1** — `GroupShuffleSplit`, balanced `class_weight`, confusion matrix, classification report, ROC-AUC & PR-AUC
- **Pillow** — Server-side PNG rendering for RGB, False Color, NDWI, and Grad-CAM overlays

### Backend API
- **FastAPI** + **Uvicorn** — REST API serving scene previews, inference, file uploads, metrics, background training, dataset downloads, and the built React SPA
- **python-multipart** — Multipart GeoTIFF band upload handling

### Frontend Web Application
- **React 18** + **Vite 6** — Single-page scientific dashboard
- **Leaflet** — Interactive geographic map of SEN12-FLOOD scene footprints (`label.geojson` bounding boxes)
- **Lucide React** — Vector iconography
- **Custom CSS + SVG Charts** — Epoch accuracy/loss curves, ROC curve, 2×2 confusion matrix

---

## 4. System Architecture & Key Features

### Deep Learning Models (`Code/train.py`)
- **Custom 5-Band CNN (`--model cnn`, default)**:
  - Input: `128 × 128 × 5` (`B04`, `B03`, `B02`, `B08`, `NDWI`)
  - Augmentation: `RandomFlip` (horizontal & vertical) + `RandomRotation(0.1)`
  - Backbone: 3 × (`Conv2D` + `BatchNormalization` + `ReLU` + `MaxPooling2D`) with `32 → 64 → 128` filters
  - Head: `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(64, relu)` → `Dense(2, softmax)`
- **Transfer Learning Backbones (`--model vgg | resnet50 | efficientnet`)**:
  - Input: `128 × 128 × 3` (`B04`, `B03`, `B02`) with frozen ImageNet weights, `GlobalAveragePooling2D`, `Dropout(0.3)`, `Dense(128, relu)`, `Dense(2, softmax)`
- **Training Safeguards**:
  - Automatic balanced **class weights** (`compute_class_weight`)
  - **EarlyStopping** (`patience=5`, `restore_best_weights=True`) & **ReduceLROnPlateau** (`factor=0.5`, `patience=2`) when `epochs >= 4`

### Interactive Web Dashboard (`frontend/`)
1. **Scene Explorer & Inference**:
   - Browse scenes via a searchable/filterable **List** or an interactive **Leaflet Map**
   - Switch between 4 spectral views: **True Color (RGB)**, **False Color (NIR)**, **Water Index (NDWI)**, and **Grad-CAM (AI Focus)**
   - Run inference and inspect class probabilities, ground-truth match status, and NDWI water-area fraction
2. **Custom GeoTIFF Upload**:
   - Upload individual `.tif` bands (`B04`, `B03`, `B02`, and optional `B08`) from any scene to generate RGB/NDWI/Grad-CAM previews and flood predictions
3. **Evaluation & Training Studio**:
   - **SEN12-FLOOD Dataset Downloader**: Download additional sites directly from the browser
   - **Train Model Studio**: Launch `CNN`, `VGG16`, `ResNet50`, or `EfficientNetB0` training runs with live terminal logs
   - **Evaluation Analytics**: Test accuracy, flood recall, flood F1, macro F1, ROC-AUC, PR-AUC, SVG training & ROC curves, 2×2 confusion matrix, side-by-side model comparison, and a test-split predictions/error gallery

---

## 5. Project Structure

```text
Flood-Detection---Satellite-Images/
├── Code/
│   ├── api.py              # FastAPI server (previews, Grad-CAM, inference, training, downloads, SPA)
│   ├── download_data.py    # Public SEN12-FLOOD Sentinel-2 GeoTIFF & GeoJSON downloader
│   ├── train.py            # Preprocessing, site-disjoint splits, model training & evaluation
│   └── predict.py          # CLI inference on a single scene directory
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── api.js
│       ├── App.jsx
│       ├── index.css
│       ├── main.jsx
│       └── components/
│           ├── SceneExplorer.jsx
│           ├── SceneMap.jsx
│           ├── CustomUpload.jsx
│           └── MetricsAndTrain.jsx
├── data/                   # Local datasets (gitignored; e.g., data/demo/)
├── results/                # Saved .keras models & *_metrics.json reports (gitignored)
├── .gitignore
├── LICENSE                 # Apache License 2.0
├── README.md
└── requirements.txt
```

---

## 6. Cloning & Local Setup (Windows / PowerShell)

### Prerequisites
- **Git**
- **64-bit Python 3.12** (and Microsoft Visual C++ x64 Redistributable for TensorFlow on Windows)
- **Node.js 18+** (for building the React frontend)

### Step-by-Step Installation

```powershell
# 1. Clone the repository
git clone https://github.com/mythreyareddyannadi/Flood-Detection-Using-Satellite-Images.git
cd Flood-Detection-Using-Satellite-Images

# 2. Create and activate/use Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check

# 3. Install frontend dependencies and build the React bundle
Push-Location frontend
npm.cmd install
npm.cmd run build
Pop-Location

# 4. Download the 16-scene demo dataset (both flood and no-flood classes)
.\.venv\Scripts\python.exe Code/download_data.py

# 5. Train an initial model (saves results/cnn.keras and results/cnn_metrics.json)
.\.venv\Scripts\python.exe Code/train.py --epochs 8
```

---

## 7. Running the Project

### Option A: Web Dashboard (Recommended)
Start the FastAPI backend (which automatically serves the built React app from `frontend/dist/`):

```powershell
.\.venv\Scripts\python.exe Code/api.py
```

Open **http://127.0.0.1:8000** in your browser.

*(For frontend hot-reload development, run `.\.venv\Scripts\python.exe Code/api.py` in one terminal and `Push-Location frontend; npm.cmd run dev` in another, then open `http://localhost:5173`.)*

### Option B: Command-Line Scripts

```powershell
# Predict on a single scene
.\.venv\Scripts\python.exe Code/predict.py data/demo/0001_2018-12-18

# Download a larger dataset (e.g., 30 sites, or --tiles 0 for all sites)
.\.venv\Scripts\python.exe Code/download_data.py --tiles 30 --data data/experiment

# Train and compare models on the larger dataset
.\.venv\Scripts\python.exe Code/train.py --data data/experiment --output results/exp_cnn --model cnn --epochs 20
.\.venv\Scripts\python.exe Code/train.py --data data/experiment --output results/exp_vgg --model vgg --epochs 20
.\.venv\Scripts\python.exe Code/train.py --data data/experiment --output results/exp_resnet --model resnet50 --epochs 20
.\.venv\Scripts\python.exe Code/train.py --data data/experiment --output results/exp_effnet --model efficientnet --epochs 20
```

---

## 8. Evaluation Metrics & Current Demo Baseline

### Metrics Tracked
Each training run writes `<model>_metrics.json` containing:
- **Test Accuracy & Loss**
- **Precision, Recall, F1-Score** (per class: `no flood` & `flood`, plus macro/weighted averages)
- **ROC-AUC & PR-AUC** (plus ROC curve `fpr`/`tpr` coordinates)
- **2×2 Confusion Matrix** (rows = actual, columns = predicted, order: `no flood`, `flood`)
- **Site-Disjoint Split Summary** & **Per-Scene Test Predictions**

### Current 16-Scene Demo Baseline (`results/cnn_metrics.json`)
Running `Code/train.py --epochs 8` on the 16-scene `data/demo` subset produces:
- **Split**: `9` train scenes (4 no-flood / 5 flood) · `3` validation scenes (1 / 2) · `4` test scenes (3 / 1)
- **Test Accuracy**: `25.0%` (`loss: 0.7163`)
- **Flood Recall / F1**: `100.0%` recall / `0.40` F1 (`confusion_matrix: [[0, 3], [0, 1]]`)
- **ROC-AUC / PR-AUC**: `0.333` / `0.333`

> **Note for Project Evaluation:** The 16-scene `data/demo` subset is intended only to verify the end-to-end pipeline. For final-year evaluation and model benchmarking, download at least **30–50+ sites** (`--tiles 30` or `--tiles 0`) and train for **15–25 epochs**.

---

## 9. REST API Reference

| Method & Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Lists available datasets under `data/` and `.keras` models under `results/` |
| `GET /api/scenes?dataset=demo` | Returns scene metadata, labels, bands, `bbox`, and `center` coordinates |
| `GET /api/scenes/{dataset}/{scene_id}/preview?mode=rgb\|false_color\|ndwi\|gradcam` | Renders PNG satellite composite or Grad-CAM overlay |
| `POST /api/predict` | Runs model inference on an existing scene |
| `POST /api/predict-upload` | Runs inference + composite/Grad-CAM rendering on uploaded `.tif` bands |
| `GET /api/metrics` | Returns all saved `*_metrics.json` evaluation reports |
| `POST /api/train` / `GET /api/train/status` | Starts background training and streams logs |
| `POST /api/download` / `GET /api/download/status` | Starts background SEN12-FLOOD download and streams logs |

---

## 10. Dataset & License Attribution

- **Dataset**: [ESA SEN12-FLOOD](https://source.coop/esa/sen12flood) — licensed under **CC BY 4.0**.
- **Code License**: **Apache License 2.0** — see [LICENSE](LICENSE).
