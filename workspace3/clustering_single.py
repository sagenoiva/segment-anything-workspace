#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""clustering_single.py

Single-sample KMeans test. Call run_single(...) with explicit parameters.
"""

from pathlib import Path

import cv2
import numpy as np


def feature_to_samples(features):
    """Convert ONNX features to KMeans samples and return original H, W."""
    features = np.asarray(features)

    if features.ndim == 4:
        if features.shape[0] != 1:
            raise ValueError(f"features batch must be 1, got {features.shape[0]}")
        features = features[0]

    if features.ndim == 3:
        c, h, w = features.shape
        samples = np.transpose(features, (1, 2, 0)).reshape(-1, c)
    elif features.ndim == 2:
        h, w = features.shape
        samples = features.reshape(-1, 1)
    else:
        raise ValueError(f"unsupported features shape: {features.shape}")

    return samples.astype(np.float32), h, w


def upsample_features(features, target_h, target_w):
    """Upsample feature map to the source TIFF size before clustering."""
    from scipy.ndimage import zoom

    features = np.asarray(features)
    if features.ndim == 4:
        if features.shape[0] != 1:
            raise ValueError(f"features batch must be 1, got {features.shape[0]}")
        features = features[0]

    if features.ndim != 3:
        raise ValueError(f"unsupported features shape: {features.shape}")

    _, h, w = features.shape
    return zoom(
        features,
        (1, target_h / h, target_w / w),
        order=1,
        mode="reflect",
    ).astype(np.float32)


def cluster_features(features, n_clusters=5):
    """Run KMeans and return (labels_map, centers)."""
    samples, h, w = feature_to_samples(features)

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        0.2,
    )
    _, labels, centers = cv2.kmeans(
        samples,
        n_clusters,
        None,
        criteria,
        5,
        cv2.KMEANS_PP_CENTERS,
    )

    labels = labels.reshape(h, w).astype(np.uint8)
    return labels, centers


def write_cluster_tif(output_path, labels, source_tif):
    """Write cluster labels as GeoTIFF using source_tif CRS/transform."""
    import rasterio

    with rasterio.open(source_tif) as src:
        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=labels.shape[0],
            width=labels.shape[1],
            count=1,
            dtype=labels.dtype,
            crs=src.crs,
            transform=src.transform,
            compress="lzw",
        ) as dst:
            dst.write(labels, 1)


def run_single(features_path, source_tif_path, output_dir=None, n_clusters=5):
    """Process one features.npy file.

    Args:
        features_path: path to *_features.npy
        source_tif_path: original tif used for CRS/transform
        output_dir: output directory; defaults to features file directory
        n_clusters: number of KMeans clusters

    Returns:
        npy_path, tif_path, labels, centers
    """
    feature_path = Path(features_path)
    if not feature_path.exists():
        raise FileNotFoundError(f"features file not found: {feature_path}")

    source_tif = Path(source_tif_path)
    if not source_tif.exists():
        raise FileNotFoundError(f"source tif not found: {source_tif}")

    output_dir = Path(output_dir) if output_dir else feature_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = feature_path.name[: -len("_features.npy")]
    features = np.load(feature_path)

    print(f"Feature: {feature_path}")
    print(f"Feature shape: {features.shape}")

    import rasterio
    with rasterio.open(source_tif) as src:
        source_h, source_w = src.height, src.width
    print(f"Source TIFF size: {source_w} x {source_h}")

    features = upsample_features(features, source_h, source_w)
    print(f"Upsampled feature shape: {features.shape}")

    labels, centers = cluster_features(features, n_clusters=n_clusters)
    print(f"Labels: {labels.shape}, dtype={labels.dtype}")
    print(f"Cluster IDs: {np.unique(labels)}")
    print(f"Centers: {centers.shape}")

    npy_path = output_dir / f"{stem}_cluster{n_clusters}_single.npy"
    np.save(npy_path, labels)
    print(f"Saved: {npy_path}")

    tif_path = output_dir / f"{stem}_cluster{n_clusters}_single.tif"
    write_cluster_tif(tif_path, labels, source_tif)
    print(f"Saved: {tif_path}")

    return npy_path, tif_path, labels, centers


if __name__ == "__main__":
    # Fill these parameters below, then run this file.
    FEATURES_PATH = r"E:\code_python\orbook\segment-anything\output_mask\340881000096_2025_0.5m\tile_r000_c011_features.npy"
    SOURCE_TIF_PATH = r"E:\code_python\orbook\segment-anything\output\340881000096_2025_0.5m\tile_r000_c011.tif"
    OUTPUT_DIR = r"E:\code_python\orbook\segment-anything\output_mask_clustering_test\340881000096_2025_0.5m\tile_r000_c011_clustering.tif"
    N_CLUSTERS = 5

    if FEATURES_PATH and SOURCE_TIF_PATH:
        run_single(FEATURES_PATH, SOURCE_TIF_PATH, OUTPUT_DIR, N_CLUSTERS)
    else:
        print("Please fill FEATURES_PATH and SOURCE_TIF_PATH at the bottom of this file.")
