#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
utility helpers for logging, seeding, device reporting, and font discovery.

this module is dependency-light and defensive. it avoids global state and exposes
pure helpers where possible.
"""

from __future__ import annotations

import os
import sys
import glob
import random
import logging
from typing import List, Optional, Tuple, Sequence

import numpy as np
import tensorflow as tf


def setup_logging(verbosity: str = "INFO") -> logging.Logger:
    """
    configure structured logging.

    args:
        verbosity: one of DEBUG, INFO, WARNING, ERROR, CRITICAL.

    returns:
        a configured root logger.
    """
    level = getattr(logging, verbosity.upper(), logging.INFO)
    logger = logging.getLogger("foundation_mnist")
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = "[%(asctime)s] %(levelname)s %(name)s %(message)s"
        handler.setFormatter(logging.Formatter(fmt))
        logger.addHandler(handler)
    logger.propagate = False
    logger.debug("logger initialized")
    return logger


def set_global_seed(seed: int = 1337) -> None:
    """
    set seeds for python, numpy, and tensorflow to improve reproducibility.

    note: full determinism is not guaranteed on gpu, but this reduces variance.

    args:
        seed: integer seed.
    """
    import os
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def report_devices(logger: logging.Logger) -> None:
    """
    log available tf devices and memory growth status.
    """
    physical_gpus = tf.config.list_physical_devices("GPU")
    physical_cpus = tf.config.list_physical_devices("CPU")
    logger.info(f"found {len(physical_cpus)} cpu device(s) and {len(physical_gpus)} gpu device(s)")
    for gpu in physical_gpus:
        logger.info(f"gpu device: {gpu}")
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as e:
            logger.warning(f"could not set memory growth on {gpu}: {e}")


def find_system_fonts(logger: logging.Logger) -> List[str]:
    """
    heuristically discover truetype fonts on mac, linux, and windows.

    returns:
        list of font file paths. empty list if none found.
    """
    candidates = []
    search_roots: Sequence[str] = [
        "/System/Library/Fonts",
        "/Library/Fonts",
        os.path.expanduser("~/Library/Fonts"),
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        "C:\\Windows\\Fonts",
    ]
    patterns = ["**/*.ttf", "**/*.otf", "*.ttf", "*.otf"]
    for root in search_roots:
        if os.path.isdir(root):
            for pat in patterns:
                candidates.extend(glob.glob(os.path.join(root, pat), recursive=True))
    # deduplicate while preserving order
    seen = set()
    fonts = []
    for p in candidates:
        if p not in seen:
            fonts.append(p)
            seen.add(p)
    logger.info(f"discovered {len(fonts)} font files")
    return fonts


def estimate_synth_disk_usage(num_samples: int, shard_size: int) -> float:
    """
    rough tfrecords disk usage in gigabytes. grayscale 28x28 bytes plus tfrecord overhead.

    args:
        num_samples: total synthetic examples.
        shard_size: examples per tfrecord.

    returns:
        approximate size in gb.
    """
    bytes_per_img = 28 * 28  # uint8 grayscale
    feature_overhead = 40     # metadata overhead per example, rough
    per_example = bytes_per_img + feature_overhead
    total_bytes = num_samples * per_example
    # add shard overhead
    total_bytes *= 1.05
    return total_bytes / (1024 ** 3)
