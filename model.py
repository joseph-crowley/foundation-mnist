#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
resnet-like backbone and classifier head for 28x28 grayscale inputs.

the network is intentionally compact yet strong for mnist scale:
- stem conv 3x3
- residual stages with widths 32, 64, 128
- global average pooling and dense head

adamw optimizer and cosine schedule are used in training.
"""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def conv_bn_act(x: tf.Tensor, filters: int, kernel: int, stride: int = 1) -> tf.Tensor:
    x = layers.Conv2D(filters, kernel, strides=stride, padding="same", use_bias=False,
                      kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization(momentum=0.9, epsilon=1e-5)(x)
    x = layers.ReLU()(x)
    return x


def basic_block(x: tf.Tensor, filters: int, stride: int) -> tf.Tensor:
    shortcut = x
    x = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False,
                      kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization(momentum=0.9, epsilon=1e-5)(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, strides=1, padding="same", use_bias=False,
                      kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization(momentum=0.9, epsilon=1e-5)(x)
    if shortcut.shape[-1] != filters or stride != 1:
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding="same", use_bias=False,
                                 kernel_initializer="he_normal")(shortcut)
        shortcut = layers.BatchNormalization(momentum=0.9, epsilon=1e-5)(shortcut)
    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    return x


def build_backbone(input_shape: Tuple[int, int, int] = (28, 28, 1)) -> keras.Model:
    inputs = keras.Input(shape=input_shape)
    x = conv_bn_act(inputs, 32, 3)
    x = basic_block(x, 32, 1)
    x = basic_block(x, 32, 1)
    x = basic_block(x, 64, 2)
    x = basic_block(x, 64, 1)
    x = basic_block(x, 128, 2)
    x = basic_block(x, 128, 1)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(256, activation="relu")(x)
    return keras.Model(inputs, outputs, name="mnist_backbone")


def build_classifier(num_classes: int = 10) -> keras.Model:
    inputs = keras.Input(shape=(28, 28, 1))
    backbone = build_backbone(input_shape=(28, 28, 1))
    x = backbone(inputs)
    x = layers.Dropout(0.2)(x)
    logits = layers.Dense(num_classes, activation=None, name="logits")(x)
    outputs = layers.Softmax(name="probs")(logits)
    model = keras.Model(inputs, outputs, name="mnist_classifier")
    return model
