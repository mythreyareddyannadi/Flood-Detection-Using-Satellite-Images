# Flood Detection from Satellite Images

Deep learning pipeline to classify **Sentinel-2** satellite scenes as **flood** or **no flood** using the **SEN12-FLOOD** dataset.

## Project Structure

- `Code/download_data.py` — Downloads Sentinel-2 GeoTIFF bands (`B04`, `B03`, `B02`, `B08`) and per-scene `label.geojson` labels from the public SEN12-FLOOD mirror.
- `Code/train.py` — Resamples and stacks spectral bands to `128 × 128`, performs site-disjoint train/validation/test splitting (`GroupShuffleSplit`), trains a custom 4-band CNN (`--model cnn`) or frozen ImageNet VGG16 classifier (`--model vgg`), and saves the model and evaluation metrics to `results/`.
- `Code/predict.py` — Loads a saved `.keras` model and predicts `no flood` vs `flood` probabilities for a scene directory.
- `requirements.txt` — Python dependencies (`tensorflow`, `numpy`, `rasterio`, `scikit-learn`).

## Setup (Windows / PowerShell)

Requires 64-bit Python 3.12 (and Microsoft Visual C++ x64 Redistributable for TensorFlow on Windows).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

## Quick Demo Run

```powershell
# 1. Download 16-scene demo subset (both classes)
.\.venv\Scripts\python.exe Code/download_data.py

# 2. Train the 4-band CNN (B04, B03, B02, B08)
.\.venv\Scripts\python.exe Code/train.py --epochs 3

# 3. Predict on a scene
.\.venv\Scripts\python.exe Code/predict.py data/demo/0001_2018-12-18
```

## Larger Experiment & VGG16 Comparison

For full evaluation, download a larger subset (or `--tiles 0` for all Sentinel-2 tiles) and train with more epochs:

```powershell
.\.venv\Scripts\python.exe Code/download_data.py --tiles 30 --data data/experiment
.\.venv\Scripts\python.exe Code/train.py --data data/experiment --output results/experiment_cnn --epochs 20
.\.venv\Scripts\python.exe Code/train.py --data data/experiment --output results/experiment_vgg --model vgg --epochs 20
```

Trained models and JSON reports (site splits, training history, test accuracy, confusion matrix, precision/recall/F1) are saved in the output directory (`results/` by default).

## Dataset & License

- **Dataset**: [ESA SEN12-FLOOD](https://source.coop/esa/sen12flood) (CC BY 4.0)
- **License**: Apache License 2.0 (see [LICENSE](LICENSE))
