"""Train and evaluate a flood/no-flood classifier on SEN12-FLOOD Sentinel-2 scenes."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

from download_data import BANDS

SIZE = 128
CLASSES = ["no flood", "flood"]
SEED = 42
MODEL_CHOICES = ["cnn", "vgg", "resnet50", "efficientnet"]


def pixels(folder, channels):
    """Load and stack Sentinel-2 bands (and optional NDWI 5th channel) resized to SIZE."""
    raw_bands = {}
    grid = None
    base_count = min(channels, 4)
    for band in BANDS[:base_count]:
        with rasterio.open(folder / f"{band}.tif") as raster:
            geometry = (raster.crs, raster.transform, raster.shape)
            if grid is not None and geometry != grid:
                raise ValueError("Spectral bands are on different grids")
            grid = geometry
            values = raster.read(1, out_shape=(SIZE, SIZE), resampling=Resampling.bilinear)
            if not np.any(values):
                raise ValueError(f"{band} contains only zeros")
            raw_bands[band] = values.astype("float32")

    # Convert Sentinel-2 reflectance stored as scaled integers to 8-bit input.
    stacked = [
        np.clip(raw_bands[band] * (255.0 / 10000.0), 0, 255).astype("uint8")
        for band in BANDS[:base_count]
    ]
    if channels == 5:
        b03 = raw_bands["B03"]
        b08 = raw_bands["B08"]
        ndwi = (b03 - b08) / (b03 + b08 + 1e-6)
        ndwi_u8 = np.clip((ndwi + 1.0) * 127.5, 0, 255).astype("uint8")
        stacked.append(ndwi_u8)

    return np.stack(stacked, axis=-1)


def load_data(data, channels):
    images, labels, tiles, scene_meta = [], [], [], []
    for label in sorted(data.glob("*/label.geojson")):
        props = json.loads(label.read_text(encoding="utf-8"))["properties"]
        flood = props["FLOODING"]
        if isinstance(flood, str) and flood.lower() in {"true", "false"}:
            flood = flood.lower() == "true"
        if not isinstance(flood, bool):
            raise ValueError(f"Invalid FLOODING value in {label}")
        try:
            image = pixels(label.parent, channels)
        except (ValueError, RasterioIOError) as error:
            print(f"Skipping {label.parent.name}: {error}")
            continue
        images.append(image)
        labels.append(int(flood))
        tile = str(props["tile"])
        tiles.append(tile)
        date = props.get("date") or (
            label.parent.name.split("_", 1)[1] if "_" in label.parent.name else ""
        )
        scene_meta.append({"scene_id": label.parent.name, "tile": tile, "date": date})
    if len(set(tiles)) < 3 or len(set(labels)) != 2:
        raise ValueError("Need at least three sites and both classes. Download more tiles.")
    return np.stack(images), np.array(labels), np.array(tiles), scene_meta


def split_sites(labels, tiles):
    outer = GroupShuffleSplit(n_splits=100, test_size=0.2, random_state=SEED)
    for remaining, test in outer.split(labels, labels, tiles):
        if len(np.unique(labels[test])) < 2:
            continue
        inner = GroupShuffleSplit(n_splits=20, test_size=0.25, random_state=SEED)
        for train, validation in inner.split(labels[remaining], groups=tiles[remaining]):
            train, validation = remaining[train], remaining[validation]
            if all(len(np.unique(labels[part])) == 2 for part in (train, validation)):
                return train, validation, test
    raise ValueError("Could not put both classes in each site-disjoint split. Download more tiles.")


def _conv_block(x, filters):
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    return tf.keras.layers.MaxPooling2D()(x)


def build_model(kind):
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=SEED),
        tf.keras.layers.RandomRotation(0.1, seed=SEED),
    ], name="augmentation")

    if kind == "cnn":
        inputs = tf.keras.Input((SIZE, SIZE, 5))
        x = tf.keras.layers.Rescaling(1 / 255)(inputs)
        x = augment(x)
        x = _conv_block(x, 32)
        x = _conv_block(x, 64)
        x = _conv_block(x, 128)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        outputs = tf.keras.layers.Dense(2, activation="softmax")(x)
        return tf.keras.Model(inputs, outputs, name="flood_cnn_5band")

    inputs = tf.keras.Input((SIZE, SIZE, 3))
    x = augment(inputs)
    if kind == "vgg":
        # VGG16 expects RGB converted to mean-centered BGR.
        features = tf.keras.layers.Normalization(
            mean=[103.939, 116.779, 123.68], variance=[1.0, 1.0, 1.0]
        )(tf.keras.ops.flip(x, axis=-1))
        backbone = tf.keras.applications.VGG16(
            include_top=False, weights="imagenet", input_shape=(SIZE, SIZE, 3)
        )
    elif kind == "resnet50":
        features = tf.keras.layers.Normalization(
            mean=[103.939, 116.779, 123.68], variance=[1.0, 1.0, 1.0]
        )(tf.keras.ops.flip(x, axis=-1))
        backbone = tf.keras.applications.ResNet50(
            include_top=False, weights="imagenet", input_shape=(SIZE, SIZE, 3)
        )
    elif kind == "efficientnet":
        features = x
        backbone = tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=(SIZE, SIZE, 3)
        )
    else:
        raise ValueError(f"Unsupported model kind: {kind}")

    backbone.trainable = False
    pooled = tf.keras.layers.GlobalAveragePooling2D()(backbone(features, training=False))
    pooled = tf.keras.layers.Dropout(0.3)(pooled)
    dense = tf.keras.layers.Dense(128, activation="relu")(pooled)
    outputs = tf.keras.layers.Dense(2, activation="softmax")(dense)
    return tf.keras.Model(inputs, outputs, name=f"flood_{kind}")


def batches(images, labels, indices, shuffle=False):
    dataset = tf.data.Dataset.from_tensor_slices((images[indices], labels[indices]))
    if shuffle:
        dataset = dataset.shuffle(len(indices), seed=SEED)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return dataset.batch(8).with_options(options).prefetch(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/demo"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--model", choices=MODEL_CHOICES, default="cnn")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    tf.keras.utils.set_random_seed(SEED)
    channels = 5 if args.model == "cnn" else 3
    images, labels, tiles, scene_meta = load_data(args.data, channels)
    train, validation, test = split_sites(labels, tiles)
    splits = {}
    for name, part in zip(("train", "validation", "test"), (train, validation, test)):
        splits[name] = dict(scenes=len(part), sites=sorted(set(tiles[part])),
                            class_counts=np.bincount(labels[part], minlength=2).tolist())
        print(f"{name}: {splits[name]}", flush=True)

    unique_train = np.unique(labels[train])
    weights = compute_class_weight("balanced", classes=unique_train, y=labels[train])
    class_weight = {int(cls): float(w) for cls, w in zip(unique_train, weights)}
    print(f"Class weights: {class_weight}", flush=True)

    model = build_model(args.model)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = []
    if args.epochs >= 4:
        callbacks.extend([
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
            ),
        ])

    history = model.fit(
        batches(images, labels, train, shuffle=True),
        validation_data=batches(images, labels, validation),
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
        shuffle=False,
    )
    test_data = batches(images, labels, test)
    scores = model.evaluate(test_data, return_dict=True, verbose=0)
    probs = model.predict(test_data, verbose=0)
    predictions = probs.argmax(axis=1)
    flood_probs = probs[:, 1]
    report = classification_report(
        labels[test], predictions, labels=[0, 1],
        target_names=CLASSES, zero_division=0, output_dict=True,
    )

    roc_auc = None
    pr_auc = None
    roc_points = None
    if len(np.unique(labels[test])) == 2:
        roc_auc = float(roc_auc_score(labels[test], flood_probs))
        pr_auc = float(average_precision_score(labels[test], flood_probs))
        fpr, tpr, _ = roc_curve(labels[test], flood_probs)
        roc_points = {
            "fpr": [round(float(v), 4) for v in fpr],
            "tpr": [round(float(v), 4) for v in tpr],
        }

    test_predictions = [
        {
            "scene_id": scene_meta[idx]["scene_id"],
            "tile": scene_meta[idx]["tile"],
            "date": scene_meta[idx]["date"],
            "actual": CLASSES[int(labels[idx])],
            "predicted": CLASSES[int(pred)],
            "flood_probability": round(float(f_prob), 4),
            "correct": bool(int(labels[idx]) == int(pred)),
        }
        for idx, pred, f_prob in zip(test, predictions, flood_probs)
    ]

    metrics = dict(
        model_kind=args.model,
        input_channels=channels,
        class_weight=class_weight,
        splits=splits,
        history=history.history,
        test=scores,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        roc_curve=roc_points,
        confusion_matrix=confusion_matrix(labels[test], predictions, labels=[0, 1]).tolist(),
        classification_report=report,
        test_predictions=test_predictions,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    model.save(args.output / f"{args.model}.keras")
    (args.output / f"{args.model}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Test accuracy: {scores['accuracy']:.2%}" + (f" | ROC-AUC: {roc_auc:.3f}" if roc_auc is not None else ""))
    print(f"Confusion matrix (no flood, flood): {metrics['confusion_matrix']}")
    print(f"Model and metrics saved in {args.output.resolve()}")


if __name__ == "__main__":
    main()
