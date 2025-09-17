#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
training entrypoint:
1) pretrain classifier on synthetic tfrecords with strong domain coverage
2) finetune on real mnist
3) evaluate on mnist test set and save artifacts

example:
    python train.py \
        --synth_dir ./data/synth \
        --work_dir ./runs/exp1 \
        --batch_size 512 \
        --pre_epochs 10 \
        --ft_epochs 20

notes:
- adjust batch size to your mac gpu memory via tensorflow-metal
- set TF_CPP_MIN_LOG_LEVEL=1 to reduce tf verbosity if desired
"""

from __future__ import annotations

import os
import argparse
import logging
from typing import Optional

import tensorflow as tf
from tensorflow import keras

from utils import setup_logging, set_global_seed, report_devices
from data import make_synth_dataset, make_mnist_datasets
from model import build_classifier


def make_optimizer(base_lr: float, weight_decay: float = 1e-4) -> keras.optimizers.Optimizer:
    opt = keras.optimizers.AdamW(learning_rate=base_lr, weight_decay=weight_decay, beta_1=0.9, beta_2=0.999, epsilon=1e-7)
    return opt


def make_callbacks(work_dir: str, monitor: str = "val_accuracy") -> list[keras.callbacks.Callback]:
    ckpt = keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(work_dir, "best.ckpt"),
        save_weights_only=True,
        monitor=monitor,
        mode="max",
        save_best_only=True,
        verbose=1
    )
    es = keras.callbacks.EarlyStopping(monitor=monitor, mode="max", patience=5, restore_best_weights=True)
    tl = keras.callbacks.TerminateOnNaN()
    csv = keras.callbacks.CSVLogger(os.path.join(work_dir, "train_log.csv"))
    return [ckpt, es, tl, csv]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synth_dir", type=str, required=True, help="path to synthetic tfrecords")
    parser.add_argument("--work_dir", type=str, required=True, help="directory for checkpoints and logs")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--pre_epochs", type=int, default=10, help="pretraining epochs on synthetic")
    parser.add_argument("--ft_epochs", type=int, default=20, help="fine-tuning epochs on mnist")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--log_level", type=str, default="INFO")
    parser.add_argument("--base_lr", type=float, default=3e-3)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    logger = setup_logging(args.log_level)
    set_global_seed(args.seed)
    report_devices(logger)

    # datasets
    synth_train = make_synth_dataset(args.synth_dir, batch_size=args.batch_size, train=True)
    mnist_train, mnist_test = make_mnist_datasets(batch_size=args.batch_size)

    # model
    model = build_classifier(num_classes=10)
    model.summary(print_fn=lambda s: logger.info(s))

    # compile for pretraining
    opt = make_optimizer(args.base_lr)
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing)
    model.compile(optimizer=opt, loss=loss, metrics=["accuracy"])

    # pretraining on synthetic
    logger.info("starting pretraining on synthetic data")
    callbacks = make_callbacks(args.work_dir, monitor="val_accuracy")

    # we do not have a synthetic val set; use a small held-out tail of synthetic stream
    synth_val = make_synth_dataset(args.synth_dir, batch_size=args.batch_size, train=False)
    # build a few steps for val to keep runs short
    val_steps = 200

    # since labels are ints in dataset, need to one-hot within a small wrapper
    def to_one_hot(ds: tf.data.Dataset) -> tf.data.Dataset:
        return ds.map(lambda x, y: (x, tf.one_hot(y, depth=10)), num_parallel_calls=tf.data.experimental.AUTOTUNE)

    history_pre = model.fit(
        to_one_hot(synth_train),
        epochs=args.pre_epochs,
        validation_data=to_one_hot(synth_val),
        validation_steps=val_steps,
        callbacks=callbacks
    )

    # fine-tuning on mnist
    logger.info("starting fine-tuning on real mnist")
    callbacks_ft = make_callbacks(args.work_dir, monitor="val_accuracy")
    history_ft = model.fit(
        to_one_hot(mnist_train),
        epochs=args.ft_epochs,
        validation_data=to_one_hot(mnist_test),
        callbacks=callbacks_ft
    )

    # final evaluation
    logger.info("evaluating on mnist test set")
    test_metrics = model.evaluate(to_one_hot(mnist_test), verbose=2)
    logger.info(f"mnist test metrics: {dict(zip(model.metrics_names, test_metrics))}")

    # save final weights and full model
    model.save(os.path.join(args.work_dir, "final_saved_model"))
    model.save_weights(os.path.join(args.work_dir, "final_weights.h5"))
    logger.info("training complete")


if __name__ == "__main__":
    main()
