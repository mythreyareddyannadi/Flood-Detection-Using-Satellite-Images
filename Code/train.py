"""Train and evaluate a flood/no-flood classifier on SEN12-FLOOD Sentinel-2 scenes."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
import tensorflow as tf

from download_data import BANDS

SIZE = 128
CLASSES = ["no flood", "flood"]
SEED = 42


def pixels(folder, channels):
    bands = []
    grid = None
    for band in BANDS[:channels]:
        with rasterio.open(folder / f"{band}.tif") as raster:
            geometry = (raster.crs, raster.transform, raster.shape)
            if grid is not None and geometry != grid:
                raise ValueError("Spectral bands are on different grids")
            grid = geometry
            values = raster.read(1, out_shape=(SIZE, SIZE), resampling=Resampling.bilinear)
            if not np.any(values):
                raise ValueError(f"{band} contains only zeros")
            # Convert Sentinel-2 reflectance stored as scaled integers to 8-bit input.
            bands.append(np.clip(values.astype("float32") * (255 / 10000), 0, 255).astype("uint8"))
    return np.stack(bands, axis=-1)


def load_data(data, channels):
    images, labels, tiles = [], [], []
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
        tiles.append(str(props["tile"]))
    if len(set(tiles)) < 3 or len(set(labels)) != 2:
        raise ValueError("Need at least three sites and both classes. Download more tiles.")
    return np.stack(images), np.array(labels), np.array(tiles)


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


def build_model(kind):
    if kind == "cnn":
        layers = [
            tf.keras.Input((SIZE, SIZE, 4)),
            tf.keras.layers.Rescaling(1 / 255),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
        ]
    else:
        inputs = tf.keras.Input((SIZE, SIZE, 3))
        # VGG16 expects RGB input converted to mean-centered BGR.
        features = tf.keras.layers.Normalization(
            mean=[103.939, 116.779, 123.68], variance=[1.0, 1.0, 1.0]
        )(tf.keras.ops.flip(inputs, axis=-1))
        vgg = tf.keras.applications.VGG16(
            include_top=False, weights="imagenet", input_shape=(SIZE, SIZE, 3)
        )
        vgg.trainable = False
        outputs = tf.keras.layers.Flatten()(vgg(features, training=False))
        outputs = tf.keras.layers.Dense(128, activation="relu")(outputs)
        return tf.keras.Model(inputs, tf.keras.layers.Dense(2, activation="softmax")(outputs))
    return tf.keras.Sequential(layers + [
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(2, activation="softmax"),
    ])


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
    parser.add_argument("--model", choices=["cnn", "vgg"], default="cnn")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    tf.keras.utils.set_random_seed(SEED)
    images, labels, tiles = load_data(args.data, 4 if args.model == "cnn" else 3)
    train, validation, test = split_sites(labels, tiles)
    splits = {}
    for name, part in zip(("train", "validation", "test"), (train, validation, test)):
        splits[name] = dict(scenes=len(part), sites=sorted(set(tiles[part])),
                            class_counts=np.bincount(labels[part], minlength=2).tolist())
        print(f"{name}: {splits[name]}", flush=True)
    model = build_model(args.model)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(batches(images, labels, train, shuffle=True),
                        validation_data=batches(images, labels, validation), epochs=args.epochs)
    test_data = batches(images, labels, test)
    scores = model.evaluate(test_data, return_dict=True, verbose=0)
    predictions = model.predict(test_data, verbose=0).argmax(axis=1)
    report = classification_report(labels[test], predictions, labels=[0, 1],
                                   target_names=CLASSES, zero_division=0, output_dict=True)
    metrics = dict(splits=splits, history=history.history, test=scores,
                   confusion_matrix=confusion_matrix(labels[test], predictions, labels=[0, 1]).tolist(),
                   classification_report=report)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save(args.output / f"{args.model}.keras")
    (args.output / f"{args.model}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Test accuracy: {scores['accuracy']:.2%}")
    print(f"Confusion matrix (no flood, flood): {metrics['confusion_matrix']}")
    print(f"Model and metrics saved in {args.output.resolve()}")


if __name__ == "__main__":
    main()
