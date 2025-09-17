#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
synthetic digit generator for foundation pretraining.

we procedurally render digits 0 to 9 using system truetype fonts and apply
strong domain randomization:
- pose: rotation, scale, translation, shear
- geometry: dilation or erosion via min/max filters, elastic mesh warps
- photometric: brightness, contrast, gaussian blur, gaussian noise, inversion
- background: low-amplitude noise textures

output is written as tfrecords shards with uint8 grayscale 28x28 images.

usage example:
    python gen_synth.py --out_dir ./data/synth --num_samples 200000 --shard_size 10000

notes:
- fonts are optional but improve diversity. if none found, we fallback to a default PIL font.
- the generator is stateless and parallelizable across processes by choosing disjoint seeds and shard ranges.
"""

from __future__ import annotations

import os
import io
import math
import argparse
import logging
from typing import Tuple, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps, ImageChops

import tensorflow as tf

from utils import setup_logging, set_global_seed, report_devices, find_system_fonts, estimate_synth_disk_usage


# ----------------------------- rendering primitives ----------------------------- #

def _random_affine_params(rng: np.random.Generator) -> Tuple[float, float, float, float, float, float]:
    """
    sample affine parameters: rotation deg, shear x deg, shear y deg, scale, tx, ty in pixels for a 112x112 canvas.
    """
    rot = rng.uniform(-25.0, 25.0)
    shear_x = rng.uniform(-15.0, 15.0)
    shear_y = rng.uniform(-8.0, 8.0)
    scale = rng.uniform(0.75, 1.20)
    tx = rng.uniform(-6.0, 6.0)
    ty = rng.uniform(-6.0, 6.0)
    return rot, shear_x, shear_y, scale, tx, ty


def _pil_affine(img: Image.Image, rot: float, shear_x: float, shear_y: float, scale: float, tx: float, ty: float) -> Image.Image:
    """
    apply an affine transform using PIL to a 112x112 image. fill with white.
    """
    w, h = img.size
    cx, cy = w / 2.0, h / 2.0
    # convert degrees to radians
    r = math.radians(rot)
    sx = math.tan(math.radians(shear_x))
    sy = math.tan(math.radians(shear_y))
    a = scale * math.cos(r) + sy * scale * math.sin(r)
    b = -scale * math.sin(r) + sy * scale * math.cos(r)
    c = tx + cx - a * cx - b * cy
    d = sx * scale * math.cos(r) + scale * math.sin(r)
    e = -sx * scale * math.sin(r) + scale * math.cos(r)
    f = ty + cy - d * cx - e * cy
    # affine matrix for PIL is (a, b, c, d, e, f)
    return img.transform((w, h), Image.AFFINE, (a, b, c, d, e, f), resample=Image.BILINEAR, fillcolor=255)


def _random_mesh_warp(img: Image.Image, rng: np.random.Generator, grid: int = 4, max_jitter: float = 4.0) -> Image.Image:
    """
    apply a coarse mesh warp by jittering control points on a regular grid.

    args:
        img: input PIL image.
        rng: random generator.
        grid: number of cells per axis.
        max_jitter: max control point displacement in pixels.

    returns:
        warped image.
    """
    w, h = img.size
    dx = w // grid
    dy = h // grid
    mesh = []
    for i in range(grid):
        for j in range(grid):
            x0, y0 = i * dx, j * dy
            x1, y1 = (i + 1) * dx, (j + 1) * dy
            # destination quad with jittered corners
            q = [
                (x0 + rng.uniform(-max_jitter, max_jitter), y0 + rng.uniform(-max_jitter, max_jitter)),
                (x1 + rng.uniform(-max_jitter, max_jitter), y0 + rng.uniform(-max_jitter, max_jitter)),
                (x1 + rng.uniform(-max_jitter, max_jitter), y1 + rng.uniform(-max_jitter, max_jitter)),
                (x0 + rng.uniform(-max_jitter, max_jitter), y1 + rng.uniform(-max_jitter, max_jitter)),
            ]
            mesh.append(((x0, y0, x1, y1), q))
    try:
        return img.transform(img.size, Image.MESH, mesh, resample=Image.BILINEAR)
    except (IndexError, ValueError):
        # fallback if mesh warp fails
        return img


def _random_thickness(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """
    randomly dilate or erode strokes using min/max filters without external dependencies.
    """
    choice = rng.choice(["none", "thicken", "thin"], p=[0.5, 0.3, 0.2])
    if choice == "thicken":
        radius = rng.integers(1, 2 + 1)
        return img.filter(ImageFilter.MaxFilter(size=2 * radius + 1))
    elif choice == "thin":
        radius = rng.integers(1, 1 + 1)
        return img.filter(ImageFilter.MinFilter(size=2 * radius + 1))
    else:
        return img


def _photometric_jitter(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """
    apply blur, brightness, contrast jitter, and gaussian noise.
    """
    # blur
    if rng.random() < 0.6:
        sigma = rng.uniform(0.0, 1.2)
        if sigma > 0.02:
            img = img.filter(ImageFilter.GaussianBlur(radius=float(sigma)))
    # brightness and contrast by simple linear mapping
    arr = np.array(img).astype(np.float32) / 255.0
    if rng.random() < 0.8:
        b = rng.uniform(-0.1, 0.1)
        c = rng.uniform(0.8, 1.2)
        arr = np.clip(c * arr + b, 0.0, 1.0)
    # gaussian noise
    if rng.random() < 0.7:
        std = rng.uniform(0.0, 0.12)
        if std > 1e-4:
            arr = np.clip(arr + rng.normal(0.0, std, arr.shape), 0.0, 1.0)
    # occasional inversion
    if rng.random() < 0.1:
        arr = 1.0 - arr
    return Image.fromarray((arr * 255.0).astype(np.uint8))


def _background_noise(rng: np.random.Generator, size: Tuple[int, int]) -> Image.Image:
    """
    generate a faint background texture to reduce train-test domain gap.
    """
    h, w = size
    base = rng.normal(0.5, 0.02, (h, w)).astype(np.float32)
    # low frequency smoothing
    k = rng.integers(1, 3 + 1)
    for _ in range(int(k)):
        base = (np.pad(base, 1, mode="edge")[1:-1, 1:-1] +
                np.pad(base, 1, mode="edge")[1:-1, :-2] +
                np.pad(base, 1, mode="edge")[1:-1, 2:] +
                np.pad(base, 1, mode="edge")[:-2, 1:-1] +
                np.pad(base, 1, mode="edge")[2:, 1:-1]) / 5.0
    base = np.clip(base, 0.0, 1.0)
    return Image.fromarray((base * 255.0).astype(np.uint8))


def render_digit(
    digit: int,
    fonts: list[str],
    rng: np.random.Generator,
    canvas: int = 112
) -> Image.Image:
    """
    render a single grayscale digit on a high-res square canvas, apply geometry and photometric transforms,
    composite over a faint background, and downsample to 28x28.

    args:
        digit: 0..9
        fonts: list of font file paths to sample from
        rng: numpy generator
        canvas: side length in pixels for high-res rendering

    returns:
        PIL image mode L, size 28x28.
    """
    assert 0 <= digit <= 9
    bg = _background_noise(rng, (canvas, canvas))
    img = Image.new("L", (canvas, canvas), color=255)
    draw = ImageDraw.Draw(img)

    # font selection and size
    use_default = False
    font_size = int(rng.uniform(canvas * 0.55, canvas * 0.95))
    font_path = None
    if fonts:
        font_path = str(fonts[rng.integers(0, len(fonts))])
        try:
            font = ImageFont.truetype(font_path, font_size)
        except Exception:
            use_default = True
    if not fonts or use_default:
        font = ImageFont.load_default()

    # draw centered digit
    text = str(digit)
    # Use textbbox instead of deprecated textsize for newer PIL versions
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
    except AttributeError:
        # Fallback for older PIL versions
        tw, th = draw.textsize(text, font=font)
    
    x0 = (canvas - tw) / 2.0 + rng.uniform(-4.0, 4.0)
    y0 = (canvas - th) / 2.0 + rng.uniform(-4.0, 4.0)
    fill = 0
    draw.text((x0, y0), text, font=font, fill=fill)

    # geometry transforms
    rot, shx, shy, sc, tx, ty = _random_affine_params(rng)
    img = _pil_affine(img, rot, shx, shy, sc, tx, ty)
    img = _random_mesh_warp(img, rng, grid=4, max_jitter=4.0)
    img = _random_thickness(img, rng)

    # photometric jitter and composite
    img = _photometric_jitter(img, rng)
    # combine with background using darken blend to keep strokes dark
    img = ImageChops.darker(img, bg)

    # downsample to 28x28 with antialias
    img = img.resize((28, 28), resample=Image.LANCZOS)

    # final cleanup: histogram stretch to normalize contrast
    arr = np.array(img).astype(np.float32)
    lo, hi = np.percentile(arr, [1.0, 99.0])
    if hi > lo:
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return Image.fromarray((arr * 255.0).astype(np.uint8))


# ----------------------------- tfrecord io ----------------------------- #

def _bytes_feature(b: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[b]))


def _int64_feature(i: int) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[i]))


def write_tfrecord_shard(path: str, images: np.ndarray, labels: np.ndarray, logger: logging.Logger) -> None:
    """
    write a shard of examples to a tfrecord file.

    args:
        path: output tfrecord path
        images: uint8 array [n, 28, 28]
        labels: int64 array [n]
    """
    assert images.dtype == np.uint8
    assert labels.dtype in (np.int64, np.int32)
    n = images.shape[0]
    with tf.io.TFRecordWriter(path, options="GZIP") as w:
        for i in range(n):
            example = tf.train.Example(features=tf.train.Features(feature={
                "image": _bytes_feature(images[i].tobytes()),
                "label": _int64_feature(int(labels[i])),
            }))
            w.write(example.SerializeToString())
    logger.info(f"wrote shard {path} with {n} examples")


# ----------------------------- main generation entrypoint ----------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, required=True, help="output directory for tfrecords")
    parser.add_argument("--num_samples", type=int, default=200_000, help="total number of synthetic examples")
    parser.add_argument("--shard_size", type=int, default=10_000, help="examples per tfrecord shard")
    parser.add_argument("--seed", type=int, default=1337, help="rng seed")
    parser.add_argument("--log_level", type=str, default="INFO", help="DEBUG, INFO, WARNING, ERROR, CRITICAL")
    args = parser.parse_args()

    logger = setup_logging(args.log_level)
    set_global_seed(args.seed)
    report_devices(logger)

    os.makedirs(args.out_dir, exist_ok=True)
    est_gb = estimate_synth_disk_usage(args.num_samples, args.shard_size)
    logger.info(f"estimated disk usage for synthetic tfrecords: {est_gb:.2f} gb")

    fonts = find_system_fonts(logger)
    if not fonts:
        logger.warning("no truetype fonts found. falling back to PIL default font. diversity will be reduced.")

    rng = np.random.default_rng(args.seed)
    num_shards = math.ceil(args.num_samples / args.shard_size)
    logger.info(f"generating {args.num_samples} examples across {num_shards} shard(s)")

    for shard in range(num_shards):
        start = shard * args.shard_size
        end = min((shard + 1) * args.shard_size, args.num_samples)
        n = end - start
        images = np.zeros((n, 28, 28), dtype=np.uint8)
        labels = np.zeros((n,), dtype=np.int64)

        for i in range(n):
            y = int(rng.integers(0, 10))
            img = render_digit(y, fonts, rng)
            images[i] = np.array(img, dtype=np.uint8)
            labels[i] = y
            if (i + 1) % 1000 == 0:
                logger.debug(f"shard {shard+1}/{num_shards}: rendered {i+1}/{n}")

        shard_path = os.path.join(args.out_dir, f"synth_{shard:05d}.tfrecord")
        write_tfrecord_shard(shard_path, images, labels, logger)

    logger.info("synthetic dataset generation complete")


if __name__ == "__main__":
    main()
