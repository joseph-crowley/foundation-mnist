#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
inference script for a trained mnist classifier.

usage:
    python infer.py --model_dir ./runs/exp1/final_saved_model

optional:
    python infer.py --model_dir ./runs/exp1/final_saved_model --show_samples 10
"""

from __future__ import annotations

import os
import argparse
import logging
import numpy as np
import tensorflow as tf

from utils import setup_logging
from data import MNIST_MEAN, MNIST_STD


def load_model(model_dir: str) -> tf.keras.Model:
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"model_dir not found: {model_dir}")
    model = tf.keras.models.load_model(model_dir)
    return model


def preprocess_batch(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32) / 255.0
    x = (x - MNIST_MEAN) / MNIST_STD
    return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--show_samples", type=int, default=0, help="print a few predictions from mnist test set")
    parser.add_argument("--log_level", type=str, default="INFO")
    args = parser.parse_args()

    logger = setup_logging(args.log_level)

    model = load_model(args.model_dir)
    logger.info("loaded model")

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = x_test[..., None]
    x = preprocess_batch(x_test)
    probs = model.predict(x, verbose=0)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_test).mean()
    logger.info(f"mnist test accuracy from saved model: {acc:.4f}")

    if args.show_samples > 0:
        for i in range(min(args.show_samples, 20)):
            logger.info(f"sample {i}: pred={preds[i]} prob={probs[i, preds[i]]:.3f} true={y_test[i]}")


if __name__ == "__main__":
    main()
