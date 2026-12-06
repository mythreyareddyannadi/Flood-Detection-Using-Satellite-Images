"""FastAPI backend for Sentinel-2 flood detection UI."""

from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
import rasterio
from rasterio.enums import Resampling
import tensorflow as tf

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from download_data import BANDS  # noqa: E402
from train import CLASSES, SIZE, pixels  # noqa: E402

app = FastAPI(title="SEN12-FLOOD Flood Detection API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_MODEL_CACHE: dict[str, tuple[float, tf.keras.Model]] = {}
_MODEL_LOCK = threading.Lock()

_TRAIN_LOCK = threading.Lock()
_TRAIN_STATE: dict = {
    "status": "idle",
    "dataset": None,
    "model": None,
    "epochs": None,
    "output_dir": None,
    "started_at": None,
    "finished_at": None,
    "returncode": None,
    "logs": [],
    "error": None,
}

_DOWNLOAD_LOCK = threading.Lock()
_DOWNLOAD_STATE: dict = {
    "status": "idle",
    "dataset": None,
    "tiles": None,
    "started_at": None,
    "finished_at": None,
    "returncode": None,
    "logs": [],
    "error": None,
}


class PredictRequest(BaseModel):
    dataset: str = "demo"
    scene_id: str
    model_path: str = "results/cnn.keras"


class TrainRequest(BaseModel):
    dataset: str = "demo"
    model: Literal["cnn", "vgg", "resnet50", "efficientnet"] = "cnn"
    epochs: int = Field(default=10, ge=1, le=100)
    output_name: str = Field(default="", max_length=64)


class DownloadRequest(BaseModel):
    dataset: str = Field(default="experiment", min_length=1, max_length=64)
    tiles: int = Field(default=30, ge=0, le=500)


def _safe_child(base: Path, *parts: str) -> Path:
    resolved_base = base.resolve()
    target = resolved_base.joinpath(*parts).resolve()
    if target != resolved_base and resolved_base not in target.parents:
        raise HTTPException(status_code=400, detail="Invalid path")
    return target


def _load_model(relative_model_path: str) -> tuple[Path, tf.keras.Model]:
    cleaned = relative_model_path.strip().replace("\\", "/")
    if cleaned.startswith("results/"):
        cleaned = cleaned[len("results/"):]
    model_path = _safe_child(RESULTS_DIR, cleaned)
    if not model_path.is_file() or model_path.suffix != ".keras":
        raise HTTPException(status_code=404, detail=f"Model not found: {relative_model_path}")
    mtime = model_path.stat().st_mtime
    key = str(model_path)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached and cached[0] == mtime:
            return model_path, cached[1]
        model = tf.keras.models.load_model(model_path, compile=False)
        _MODEL_CACHE[key] = (mtime, model)
        return model_path, model


def _list_datasets() -> list[dict]:
    if not DATA_DIR.is_dir():
        return []
    datasets = []
    for folder in sorted(DATA_DIR.iterdir()):
        if not folder.is_dir():
            continue
        scene_count = sum(1 for _ in folder.glob("*/label.geojson"))
        if scene_count > 0:
            datasets.append({"name": folder.name, "scene_count": scene_count})
    return datasets


def _detect_model_kind(stem: str) -> str:
    lower = stem.lower()
    for kind in ("efficientnet", "resnet50", "vgg"):
        if kind in lower:
            return kind
    return "cnn"


def _list_models() -> list[dict]:
    if not RESULTS_DIR.is_dir():
        return []
    models = []
    for path in sorted(RESULTS_DIR.rglob("*.keras")):
        rel = path.relative_to(ROOT_DIR).as_posix()
        models.append({
            "name": path.stem,
            "path": rel,
            "kind": _detect_model_kind(path.stem),
            "size_kb": round(path.stat().st_size / 1024, 1),
            "modified_at": path.stat().st_mtime,
        })
    return models


def _parse_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    return None


def _scene_metadata(scene_dir: Path) -> dict:
    label_file = scene_dir / "label.geojson"
    if not label_file.is_file():
        raise HTTPException(status_code=404, detail=f"Scene metadata missing: {scene_dir.name}")
    payload = json.loads(label_file.read_text(encoding="utf-8"))
    props = payload.get("properties", {})
    flood = _parse_bool(props.get("FLOODING"))
    available_bands = [b for b in BANDS if (scene_dir / f"{b}.tif").is_file()]
    tile = str(props.get("tile") or scene_dir.name.split("_")[0])
    date = props.get("date") or (scene_dir.name.split("_", 1)[1] if "_" in scene_dir.name else "")
    bbox = None
    center = None
    geom = payload.get("geometry") or {}
    coords = geom.get("coordinates")
    if isinstance(coords, list) and coords:
        try:
            ring = coords[0] if isinstance(coords[0][0], list) else coords
            xs = [pt[0] for pt in ring]
            ys = [pt[1] for pt in ring]
            min_x, max_x = round(min(xs), 4), round(max(xs), 4)
            min_y, max_y = round(min(ys), 4), round(max(ys), 4)
            bbox = [min_x, min_y, max_x, max_y]
            center = [round((min_y + max_y) / 2, 4), round((min_x + max_x) / 2, 4)]
        except (TypeError, IndexError):
            bbox = None
            center = None
    return {
        "id": scene_dir.name,
        "tile": tile,
        "date": date,
        "ground_truth": CLASSES[int(flood)] if flood is not None else None,
        "flooding": flood,
        "full_coverage": _parse_bool(props.get("FULL-DATA-COVERAGE")),
        "bands": available_bands,
        "bbox": bbox,
        "center": center,
    }


def _read_band(path: Path, max_dim: int = 512) -> np.ndarray:
    with rasterio.open(path) as src:
        scale = min(1.0, max_dim / max(src.height, src.width))
        out_h = max(1, int(round(src.height * scale)))
        out_w = max(1, int(round(src.width * scale)))
        arr = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.bilinear).astype("float32")
    return arr


def _stretch_channel(arr: np.ndarray) -> np.ndarray:
    nonzero = arr[arr > 0]
    if nonzero.size == 0:
        return np.zeros_like(arr, dtype="uint8")
    lo, hi = np.percentile(nonzero, (2, 98))
    if hi <= lo:
        lo, hi = 0.0, 3000.0
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (np.power(norm, 0.85) * 255.0).astype("uint8")


def _render_rgb_array(scene_dir: Path) -> tuple[np.ndarray, float | None]:
    b04_path = scene_dir / "B04.tif"
    b03_path = scene_dir / "B03.tif"
    b02_path = scene_dir / "B02.tif"
    b08_path = scene_dir / "B08.tif"
    for required in (b04_path, b03_path, b02_path):
        if not required.is_file():
            raise HTTPException(status_code=400, detail=f"Missing required band {required.name}")

    b04 = _read_band(b04_path)
    b03 = _read_band(b03_path)
    b02 = _read_band(b02_path)
    b08 = _read_band(b08_path) if b08_path.is_file() else None
    water_fraction = None
    if b08 is not None:
        ndwi = (b03 - b08) / (b03 + b08 + 1e-6)
        water_fraction = round(float(np.mean(ndwi > 0.05)), 4)
    rgb = np.stack([_stretch_channel(b04), _stretch_channel(b03), _stretch_channel(b02)], axis=-1)
    return rgb, water_fraction


def _render_preview_png(scene_dir: Path, mode: Literal["rgb", "false_color", "ndwi"]) -> tuple[bytes, dict]:
    b04_path = scene_dir / "B04.tif"
    b03_path = scene_dir / "B03.tif"
    b02_path = scene_dir / "B02.tif"
    b08_path = scene_dir / "B08.tif"

    for required in (b04_path, b03_path, b02_path):
        if not required.is_file():
            raise HTTPException(status_code=400, detail=f"Missing required band {required.name}")

    b04 = _read_band(b04_path)
    b03 = _read_band(b03_path)
    b02 = _read_band(b02_path)
    b08 = _read_band(b08_path) if b08_path.is_file() else None

    water_fraction = None
    if b08 is not None:
        ndwi = (b03 - b08) / (b03 + b08 + 1e-6)
        water_fraction = round(float(np.mean(ndwi > 0.05)), 4)
    else:
        ndwi = None

    if mode == "rgb":
        rgb = np.stack([_stretch_channel(b04), _stretch_channel(b03), _stretch_channel(b02)], axis=-1)
    elif mode == "false_color":
        if b08 is None:
            raise HTTPException(status_code=400, detail="B08 (NIR) band is required for False Color view")
        rgb = np.stack([_stretch_channel(b08), _stretch_channel(b04), _stretch_channel(b03)], axis=-1)
    else:
        if ndwi is None:
            raise HTTPException(status_code=400, detail="B08 (NIR) band is required for NDWI Water Index view")
        rgb = np.zeros((*ndwi.shape, 3), dtype="uint8")
        land = ndwi <= 0.0
        land_t = np.clip((ndwi[land] + 0.6) / 0.6, 0.0, 1.0)
        rgb[land, 0] = (232 - land_t * 68).astype("uint8")
        rgb[land, 1] = (236 - land_t * 58).astype("uint8")
        rgb[land, 2] = (239 - land_t * 48).astype("uint8")

        water = ~land
        water_t = np.clip(ndwi[water] / 0.55, 0.0, 1.0)
        rgb[water, 0] = (125 - water_t * 113).astype("uint8")
        rgb[water, 1] = (211 - water_t * 116).astype("uint8")
        rgb[water, 2] = (252 - water_t * 92).astype("uint8")

    img = Image.fromarray(rgb, mode="RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "water_fraction": water_fraction,
    }


def _last_conv_layer(layer_container):
    for layer in reversed(layer_container.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
    return None


def _compute_gradcam(model: tf.keras.Model, image: np.ndarray, class_idx: int = 1) -> np.ndarray:
    x = tf.cast(image[None, ...], tf.float32)

    # Check if model is sequential/functional with direct Conv2D layers vs nested pretrained backbone.
    nested_idx = None
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model) and _last_conv_layer(layer) is not None:
            nested_idx = idx
            break

    if nested_idx is not None:
        backbone = model.layers[nested_idx]
        conv_layer = _last_conv_layer(backbone)
        if conv_layer is None:
            raise ValueError("No Conv2D layer found in backbone")
        bb_probe = tf.keras.Model(backbone.inputs, [conv_layer.output, backbone.output])
        pre_layers = model.layers[:nested_idx]
        post_layers = model.layers[nested_idx + 1:]

        with tf.GradientTape() as tape:
            curr = x
            for layer in pre_layers:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                curr = layer(curr, training=False)
            conv_out, bb_out = bb_probe(curr, training=False)
            tape.watch(conv_out)
            out = bb_out
            for layer in post_layers:
                out = layer(out, training=False)
            score = out[:, class_idx]
    elif isinstance(model, tf.keras.Sequential):
        conv_layer = _last_conv_layer(model)
        if conv_layer is None:
            raise ValueError("No Conv2D layer found in model")
        with tf.GradientTape() as tape:
            curr = x
            conv_out = None
            for layer in model.layers:
                curr = layer(curr, training=False)
                if layer is conv_layer:
                    conv_out = curr
                    tape.watch(conv_out)
            score = curr[:, class_idx]
    else:
        conv_layer = _last_conv_layer(model)
        if conv_layer is None:
            raise ValueError("No Conv2D layer found in model")
        grad_model = tf.keras.Model(model.inputs, [conv_layer.output, model.outputs[0]])
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(x, training=False)
            score = preds[:, class_idx]

    grads = tape.gradient(score, conv_out)
    if grads is None:
        return np.zeros((SIZE, SIZE), dtype="float32")
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_out[0] * pooled_grads, axis=-1).numpy()
    heatmap = np.maximum(heatmap, 0.0)
    max_val = float(heatmap.max())
    if max_val > 1e-8:
        heatmap /= max_val
    return heatmap.astype("float32")


def _heatmap_colormap(norm: np.ndarray) -> np.ndarray:
    """Map [0, 1] salience to scientific amber -> orange -> crimson colormap."""
    r = np.clip(norm * 2.2, 0.0, 1.0)
    g = np.clip((norm - 0.18) * 1.8, 0.0, 1.0) * (1.0 - np.clip((norm - 0.65) * 2.5, 0.0, 1.0))
    b = np.clip((0.35 - norm) * 1.4, 0.0, 1.0) * 0.45
    return (np.stack([r, g, b], axis=-1) * 255.0).astype("uint8")


def _render_gradcam_png(scene_dir: Path, model_path: str) -> tuple[bytes, float | None]:
    _, model = _load_model(model_path)
    channels = int(model.input_shape[-1])
    try:
        image = pixels(scene_dir, channels)
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    probs = model(image[None, ...], training=False).numpy()[0]
    target_class = int(probs.argmax())
    heatmap = _compute_gradcam(model, image, class_idx=target_class)
    rgb, water_fraction = _render_rgb_array(scene_dir)
    h, w = rgb.shape[:2]

    heat_resized = np.array(
        Image.fromarray((heatmap * 255.0).astype("uint8")).resize((w, h), Image.Resampling.BICUBIC),
        dtype="float32",
    ) / 255.0
    colored = _heatmap_colormap(heat_resized)
    alpha = (0.15 + 0.55 * heat_resized)[..., None]
    blended = np.clip(rgb.astype("float32") * (1.0 - alpha) + colored.astype("float32") * alpha, 0, 255).astype("uint8")

    buf = BytesIO()
    Image.fromarray(blended, mode="RGB").save(buf, format="PNG")
    return buf.getvalue(), water_fraction


def _run_inference(scene_dir: Path, model_path: str) -> dict:
    resolved_model, model = _load_model(model_path)
    channels = int(model.input_shape[-1])
    try:
        image = pixels(scene_dir, channels)
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    probabilities = model(image[None, ...], training=False).numpy()[0]
    pred_idx = int(probabilities.argmax())
    probs = {name: round(float(prob), 6) for name, prob in zip(CLASSES, probabilities)}
    return {
        "prediction": CLASSES[pred_idx],
        "confidence": round(float(probabilities[pred_idx]), 6),
        "probabilities": probs,
        "model_path": resolved_model.relative_to(ROOT_DIR).as_posix(),
        "input_shape": [SIZE, SIZE, channels],
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "datasets": _list_datasets(),
        "models": _list_models(),
        "classes": CLASSES,
    }


@app.get("/api/scenes")
def list_scenes(dataset: str = Query(default="demo")):
    dataset_dir = _safe_child(DATA_DIR, dataset)
    if not dataset_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset}")
    scenes = []
    for label in sorted(dataset_dir.glob("*/label.geojson")):
        scenes.append(_scene_metadata(label.parent))
    return {"dataset": dataset, "count": len(scenes), "scenes": scenes}


@app.get("/api/scenes/{dataset}/{scene_id}/preview")
def scene_preview(
    dataset: str,
    scene_id: str,
    mode: Literal["rgb", "false_color", "ndwi", "gradcam"] = Query(default="rgb"),
    model_path: str = Query(default="results/cnn.keras"),
):
    scene_dir = _safe_child(DATA_DIR, dataset, scene_id)
    if not scene_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Scene not found: {scene_id}")
    if mode == "gradcam":
        png_bytes, water_fraction = _render_gradcam_png(scene_dir, model_path)
    else:
        png_bytes, stats = _render_preview_png(scene_dir, mode)
        water_fraction = stats["water_fraction"]
    headers = {}
    if water_fraction is not None:
        headers["X-Water-Fraction"] = str(water_fraction)
    return Response(content=png_bytes, media_type="image/png", headers=headers)


@app.post("/api/predict")
def predict_scene(req: PredictRequest):
    scene_dir = _safe_child(DATA_DIR, req.dataset, req.scene_id)
    if not scene_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Scene not found: {req.scene_id}")
    meta = _scene_metadata(scene_dir)
    result = _run_inference(scene_dir, req.model_path)
    _, preview_stats = _render_preview_png(scene_dir, "rgb")
    gt = meta["ground_truth"]
    return {
        **result,
        "scene": meta,
        "water_fraction": preview_stats["water_fraction"],
        "matches_ground_truth": (result["prediction"] == gt) if gt is not None else None,
    }


@app.post("/api/predict-upload")
def predict_upload(
    model_path: str = Form("results/cnn.keras"),
    b04: UploadFile = File(...),
    b03: UploadFile = File(...),
    b02: UploadFile = File(...),
    b08: UploadFile | None = File(None),
):
    with tempfile.TemporaryDirectory(prefix="flood_upload_") as tmp:
        tmp_dir = Path(tmp)
        uploads = {"B04.tif": b04, "B03.tif": b03, "B02.tif": b02}
        if b08 is not None:
            uploads["B08.tif"] = b08
        for filename, upload in uploads.items():
            content = upload.file.read()
            if not content:
                raise HTTPException(status_code=400, detail=f"Empty file uploaded for {filename}")
            (tmp_dir / filename).write_bytes(content)

        result = _run_inference(tmp_dir, model_path)
        previews = {}
        water_fraction = None
        modes: list[Literal["rgb", "false_color", "ndwi"]] = ["rgb"]
        if b08 is not None:
            modes.extend(["false_color", "ndwi"])
        for mode in modes:
            png_bytes, stats = _render_preview_png(tmp_dir, mode)
            previews[mode] = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
            if stats["water_fraction"] is not None:
                water_fraction = stats["water_fraction"]

        try:
            gradcam_bytes, _ = _render_gradcam_png(tmp_dir, model_path)
            previews["gradcam"] = "data:image/png;base64," + base64.b64encode(gradcam_bytes).decode("ascii")
        except Exception:
            pass

        return {
            **result,
            "water_fraction": water_fraction,
            "previews": previews,
        }


@app.get("/api/metrics")
def get_metrics():
    if not RESULTS_DIR.is_dir():
        return {"runs": []}
    runs = []
    for metrics_file in sorted(RESULTS_DIR.rglob("*_metrics.json")):
        try:
            payload = json.loads(metrics_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        stem = metrics_file.name.replace("_metrics.json", "")
        model_file = metrics_file.with_name(f"{stem}.keras")
        runs.append({
            "id": metrics_file.relative_to(RESULTS_DIR).as_posix(),
            "label": f"{metrics_file.parent.name}/{stem}" if metrics_file.parent != RESULTS_DIR else stem,
            "model_path": model_file.relative_to(ROOT_DIR).as_posix() if model_file.is_file() else None,
            "modified_at": metrics_file.stat().st_mtime,
            "metrics": payload,
        })
    runs.sort(key=lambda item: item["modified_at"], reverse=True)
    return {"runs": runs}


def _stream_process(cmd: list[str], state: dict, lock: threading.Lock, clear_cache: bool = False):
    env = os.environ.copy()
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip()
            if not line:
                continue
            with lock:
                state["logs"].append(line)
                if len(state["logs"]) > 200:
                    state["logs"] = state["logs"][-200:]
        rc = proc.wait()
        if clear_cache:
            with _MODEL_LOCK:
                _MODEL_CACHE.clear()
        with lock:
            state["returncode"] = rc
            state["finished_at"] = time.time()
            state["status"] = "completed" if rc == 0 else "failed"
            if rc != 0:
                state["error"] = f"Process exited with code {rc}"
    except Exception as exc:  # pragma: no cover
        with lock:
            state["status"] = "failed"
            state["finished_at"] = time.time()
            state["error"] = str(exc)


@app.post("/api/train")
def start_training(req: TrainRequest):
    dataset_dir = _safe_child(DATA_DIR, req.dataset)
    if not dataset_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Dataset not found: {req.dataset}")
    clean_name = "".join(ch for ch in req.output_name.strip() if ch.isalnum() or ch in ("-", "_"))
    output_dir = RESULTS_DIR if not clean_name else _safe_child(RESULTS_DIR, clean_name)

    with _TRAIN_LOCK:
        if _TRAIN_STATE["status"] == "running":
            raise HTTPException(status_code=409, detail="A training job is already running")
        _TRAIN_STATE.update({
            "status": "running",
            "dataset": req.dataset,
            "model": req.model,
            "epochs": req.epochs,
            "output_dir": output_dir.relative_to(ROOT_DIR).as_posix(),
            "started_at": time.time(),
            "finished_at": None,
            "returncode": None,
            "logs": [f"Starting {req.model.upper()} training on data/{req.dataset} for {req.epochs} epochs..."],
            "error": None,
        })

    cmd = [
        sys.executable,
        "-u",
        str(CODE_DIR / "train.py"),
        "--data",
        str(dataset_dir),
        "--output",
        str(output_dir),
        "--model",
        req.model,
        "--epochs",
        str(req.epochs),
    ]
    threading.Thread(
        target=_stream_process,
        args=(cmd, _TRAIN_STATE, _TRAIN_LOCK, True),
        daemon=True,
    ).start()
    return dict(_TRAIN_STATE)


@app.get("/api/train/status")
def train_status():
    with _TRAIN_LOCK:
        return dict(_TRAIN_STATE)


@app.post("/api/download")
def start_download(req: DownloadRequest):
    clean_name = "".join(ch for ch in req.dataset.strip() if ch.isalnum() or ch in ("-", "_"))
    if not clean_name:
        raise HTTPException(status_code=400, detail="Invalid dataset name")
    target_dir = _safe_child(DATA_DIR, clean_name)

    with _DOWNLOAD_LOCK:
        if _DOWNLOAD_STATE["status"] == "running":
            raise HTTPException(status_code=409, detail="A download job is already running")
        _DOWNLOAD_STATE.update({
            "status": "running",
            "dataset": clean_name,
            "tiles": req.tiles,
            "started_at": time.time(),
            "finished_at": None,
            "returncode": None,
            "logs": [f"Downloading {req.tiles or 'all'} Sentinel-2 sites into data/{clean_name}..."],
            "error": None,
        })

    cmd = [
        sys.executable,
        "-u",
        str(CODE_DIR / "download_data.py"),
        "--tiles",
        str(req.tiles),
        "--data",
        str(target_dir),
    ]
    threading.Thread(
        target=_stream_process,
        args=(cmd, _DOWNLOAD_STATE, _DOWNLOAD_LOCK, False),
        daemon=True,
    ).start()
    return dict(_DOWNLOAD_STATE)


@app.get("/api/download/status")
def download_status():
    with _DOWNLOAD_LOCK:
        return dict(_DOWNLOAD_STATE)


if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and FRONTEND_DIST.resolve() in candidate.parents and candidate.is_file():
            return FileResponse(candidate)
        index = FRONTEND_DIST / "index.html"
        if index.is_file():
            return FileResponse(index)
        raise HTTPException(status_code=404, detail="Frontend build not found")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
