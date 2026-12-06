"""Predict flood/no flood for a directory containing the required Sentinel-2 bands."""

import argparse
from pathlib import Path

import tensorflow as tf

from train import CLASSES, pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Directory containing the GeoTIFF bands")
    parser.add_argument("--model", type=Path, default=Path("results/cnn.keras"))
    args = parser.parse_args()
    model = tf.keras.models.load_model(args.model, compile=False)
    image = pixels(args.scene, model.input_shape[-1])
    probabilities = model(image[None, ...], training=False).numpy()[0]
    for name, probability in zip(CLASSES, probabilities):
        print(f"{name}: {probability:.2%}")
    print(f"Prediction: {CLASSES[probabilities.argmax()]}")


if __name__ == "__main__":
    main()
