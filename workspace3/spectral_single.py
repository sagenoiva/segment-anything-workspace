#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""spectral_single.py

Single-sample spectral clustering test, similar to clustering_single.py.
Call run_spectral_single(...) with explicit parameters.
"""

from pathlib import Path

import cv2
import numpy as np


def feature_to_samples(features):
    """Convert ONNX features to samples and return original H, W."""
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


def _rbf_kernel_chunked(x, landmarks, sigma2):
    """Compute RBF kernel K(x, landmarks) in memory-friendly chunks."""
    n = x.shape[0]
    m = landmarks.shape[0]
    out = np.empty((n, m), dtype=np.float32)
    batch = 8192

    for start in range(0, n, batch):
        end = min(start + batch, n)
        diff = x[start:end, None, :] - landmarks[None, :, :]
        sq = np.einsum("ijk,ijk->ij", diff, diff)
        out[start:end] = np.exp(-sq / (2.0 * sigma2))

    return out


def _estimate_sigma(samples, max_samples=2000):
    """Estimate RBF sigma from median pairwise distance."""
    from scipy.spatial.distance import pdist

    n = min(len(samples), max_samples)
    if n < 2:
        return 1.0

    idx = np.random.default_rng(42).choice(len(samples), n, replace=False)
    distances = pdist(samples[idx], metric="euclidean")
    return max(float(np.median(distances)), 1e-6)


def spectral_cluster_features(features, n_clusters=5, n_landmarks=None):
    """Run approximate spectral clustering using Nystrom landmarks.

    Returns:
        labels_map, embedding
    """
    samples, h, w = feature_to_samples(features)
    n_samples = samples.shape[0]

    if n_landmarks is None:
        n_landmarks = min(n_samples, max(n_clusters * 40, 256))
    n_landmarks = max(n_clusters, min(int(n_landmarks), n_samples))

    rng = np.random.default_rng(42)
    landmark_idx = rng.choice(n_samples, n_landmarks, replace=False)
    landmarks = samples[landmark_idx]

    sigma = _estimate_sigma(samples)
    sigma2 = sigma * sigma

    kernel = _rbf_kernel_chunked(landmarks, landmarks, sigma2)
    degree = kernel.sum(axis=1)
    degree_inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-10))
    w_norm = (degree_inv_sqrt[:, None] * kernel) * degree_inv_sqrt[None, :]

    eigvals, eigvecs = np.linalg.eigh(w_norm)
    top_idx = np.argsort(eigvals)[-n_clusters:]
    u = eigvecs[:, top_idx]
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-10)

    embedding = _rbf_kernel_chunked(samples, landmarks, sigma2) @ u
    embedding = embedding / np.maximum(
        np.linalg.norm(embedding, axis=1, keepdims=True),
        1e-10,
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        0.2,
    )
    _, labels, _ = cv2.kmeans(
        embedding.astype(np.float32),
        n_clusters,
        None,
        criteria,
        5,
        cv2.KMEANS_PP_CENTERS,
    )

    labels = labels.ravel().reshape(h, w).astype(np.uint8)
    return labels, embedding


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


def run_spectral_single(
    features_path,
    source_tif_path,
    output_dir=None,
    n_clusters=5,
    n_landmarks=None,
):
    """Process one features.npy file with spectral clustering.

    Args:
        features_path: path to *_features.npy
        source_tif_path: original tif used for CRS/transform
        output_dir: output directory; defaults to features file directory
        n_clusters: number of clusters
        n_landmarks: Nystrom landmark count; auto-selected when None

    Returns:
        npy_path, tif_path, labels, embedding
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

    labels, embedding = spectral_cluster_features(
        features,
        n_clusters=n_clusters,
        n_landmarks=n_landmarks,
    )
    print(f"Labels: {labels.shape}, dtype={labels.dtype}")
    print(f"Cluster IDs: {np.unique(labels)}")
    print(f"Embedding: {embedding.shape}")

    npy_path = output_dir / f"{stem}_spectral{n_clusters}_single.npy"
    np.save(npy_path, labels)
    print(f"Saved: {npy_path}")

    tif_path = output_dir / f"{stem}_spectral{n_clusters}_single.tif"
    write_cluster_tif(tif_path, labels, source_tif)
    print(f"Saved: {tif_path}")

    return npy_path, tif_path, labels, embedding


if __name__ == "__main__":
    # Fill these parameters below, then run this file.
    FEATURES_PATH = r"E:\code_python\orbook\segment-anything\output_mask\340881000096_2025_0.5m\tile_r000_c011_features.npy"
    SOURCE_TIF_PATH = r"E:\code_python\orbook\segment-anything\output\340881000096_2025_0.5m\tile_r000_c011.tif"
    OUTPUT_DIR = r"E:\code_python\orbook\segment-anything\output_mask_clustering_test\340881000096_2025_0.5m\tile_r000_c011_sp_clustering.tif"
    N_CLUSTERS = 5
    N_LANDMARKS = None

    if FEATURES_PATH and SOURCE_TIF_PATH:
        run_spectral_single(
            FEATURES_PATH,
            SOURCE_TIF_PATH,
            OUTPUT_DIR,
            N_CLUSTERS,
            N_LANDMARKS,
        )
    else:
        print("Please fill FEATURES_PATH and SOURCE_TIF_PATH at the bottom of this file.")
