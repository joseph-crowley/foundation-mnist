#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
data pipelines for synthetic tfrecords and mnist.

all images are converted to float32 in [0, 1], then standardized using mnist statistics
(mean 0.1307, std 0.3081). augmentations are light for mnist fine-tune and disabled
for evaluation.
"""

from __future__ import annotations

import os
import ssl
from typing import Tuple, Optional, Callable

import tensorflow as tf


MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def _parse_example(serialized: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    features = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "label": tf.io.FixedLenFeature([], tf.int64),
    }
    x = tf.io.parse_single_example(serialized, features)
    img = tf.io.decode_raw(x["image"], tf.uint8)
    img = tf.reshape(img, [28, 28, 1])
    y = tf.cast(x["label"], tf.int32)
    return img, y


def _preprocess(img: tf.Tensor, y: tf.Tensor, train: bool) -> Tuple[tf.Tensor, tf.Tensor]:
    img = tf.cast(img, tf.float32) / 255.0
    if train:
        # light spatial jitter
        img = tf.image.resize_with_pad(img, 32, 32)
        img = tf.image.random_crop(img, size=[28, 28, 1])
        img = tf.image.random_brightness(img, max_delta=0.1)
        img = tf.image.random_contrast(img, lower=0.8, upper=1.2)
    img = (img - MNIST_MEAN) / MNIST_STD
    return img, y


def make_synth_dataset(
    tfrecord_dir: str,
    batch_size: int,
    train: bool,
    shuffle_buffer: int = 50_000,
    num_parallel_calls: int = tf.data.experimental.AUTOTUNE
) -> tf.data.Dataset:
    """
    create a dataset from tfrecords in tfrecord_dir.
    """
    pattern = os.path.join(tfrecord_dir, "synth_*.tfrecord")
    files = tf.io.gfile.glob(pattern)
    if not files:
        raise FileNotFoundError(f"no tfrecord shards matched {pattern}")
    ds = tf.data.TFRecordDataset(files, compression_type="GZIP")
    if train:
        ds = ds.shuffle(shuffle_buffer, reshuffle_each_iteration=True)
    ds = ds.map(_parse_example, num_parallel_calls=num_parallel_calls)
    ds = ds.map(lambda x, y: _preprocess(x, y, train=train), num_parallel_calls=num_parallel_calls)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.experimental.AUTOTUNE)
    return ds


def make_mnist_datasets(
    batch_size: int,
    num_parallel_calls: int = tf.data.experimental.AUTOTUNE
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    download mnist and prepare train and test datasets.
    """
    # Workaround for SSL certificate verification issues
    ssl._create_default_https_context = ssl._create_unverified_context
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train[..., None]
    x_test = x_test[..., None]

    def _ds(x, y, train: bool) -> tf.data.Dataset:
        ds = tf.data.Dataset.from_tensor_slices((x, y))
        if train:
            ds = ds.shuffle(60_000, reshuffle_each_iteration=True)
        ds = ds.map(lambda a, b: _preprocess(a, b, train=train), num_parallel_calls=num_parallel_calls)
        ds = ds.batch(batch_size, drop_remainder=False)
        ds = ds.prefetch(tf.data.experimental.AUTOTUNE)
        return ds

    return _ds(x_train, y_train, train=True), _ds(x_test, y_test, train=False)
