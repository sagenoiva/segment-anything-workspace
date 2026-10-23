#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""org_tif_spectral_clutering.py

Spectral clustering directly on a source remote sensing TIF.
Only one result GeoTIFF is written.

Parameters are exposed through run_spectral_clustering(...).
"""

from pathlib import Path

import cv2
import numpy as np


def _rbf_kernel_chunked(x, landmarks, sigma2, batch=8192):
    """Compute RBF kernel K(x, landmarks) in memory-friendly chunks."""
    n = x.shape[0]
    m = landmarks.shape[0]
    out = np.empty((n, m), dtype=np.float32)

    for start in range(0, n, batch):
        end = min(start + batch, n)
        diff = x[start:end, None, :] - landmarks[None, :, :]
        sq = np.einsum("ijk,ijk->ij", diff, diff)
        out[start:end] = np.exp(-sq / (2.0 * sigma2))

    return out


def _estimate_sigma(samples, max_samples=2000, random_state=42):
    """Estimate RBF sigma from median pairwise distance."""
    from scipy.spatial.distance import pdist

    n = min(len(samples), max_samples)
    if n < 2:
        return 1.0

    idx = np.random.default_rng(random_state).choice(len(samples), n, replace=False)
    distances = pdist(samples[idx], metric="euclidean")
    return max(float(np.median(distances)), 1e-6)


def spectral_cluster_samples(samples, n_clusters=5, n_landmarks=None, sigma=None, random_state=42):
    """Approximate spectral clustering (Nystrom) on a sample matrix.

    samples: float32 array of shape (N, C).
    Returns labels (N,), embedding (N, n_clusters).
    """
    samples = np.asarray(samples, dtype=np.float32)
    n_samples = samples.shape[0]

    if n_landmarks is None:
        n_landmarks = min(n_samples, max(n_clusters * 30, 128))
    n_landmarks = max(n_clusters, min(int(n_landmarks), n_samples))

    rng = np.random.default_rng(random_state)
    landmark_idx = rng.choice(n_samples, n_landmarks, replace=False)
    landmarks = samples[landmark_idx]

    if sigma is None:
        sigma = _estimate_sigma(samples, random_state=random_state)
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

    return labels.ravel().astype(np.uint8), embedding


def _normalize_bands(data):
    """Normalize each band to [0, 1]."""
    data = data.astype(np.float32)
    for band in range(data.shape[0]):
        arr = data[band]
        mn, mx = float(arr.min()), float(arr.max())
        if mx > mn:
            data[band] = (arr - mn) / (mx - mn)
        else:
            data[band] = 0.0
    return data


def _read_source_tif(source_tif_path, bands=None, max_side=None):
    """Read source TIF bands and return (data, working_h, working_w, profile, original_h, original_w)."""
    import rasterio
    from scipy.ndimage import zoom

    source_tif_path = Path(source_tif_path)
    with rasterio.open(source_tif_path) as src:
        profile = src.profile
        original_h, original_w = src.height, src.width

        if bands is None:
            bands = [1, 2, 3] if src.count >= 3 else [1]
        data = src.read(bands)

    data = _normalize_bands(data)
    _, h, w = data.shape

    if max_side and max(h, w) > max_side:
        scale = max_side / max(h, w)
        data = zoom(data, (1, scale, scale), order=1)
        _, h, w = data.shape

    return data.astype(np.float32), h, w, profile, original_h, original_w


def _upscale_labels(labels, h, w, target_h, target_w):
    """Nearest-neighbor upscale labels back to the original source size."""
    from scipy.ndimage import zoom

    if (h, w) == (target_h, target_w):
        return labels.reshape(h, w).astype(np.uint8)

    labels_2d = labels.reshape(h, w).astype(np.float32)
    labels_2d = zoom(
        labels_2d,
        (target_h / h, target_w / w),
        order=0,
    )
    return np.round(labels_2d).astype(np.uint8)


def _write_result_tif(output_tif_path, labels, profile, original_h, original_w):
    """Write only the result GeoTIFF with the source georeference."""
    import rasterio

    output_tif_path = Path(output_tif_path)
    output_tif_path.parent.mkdir(parents=True, exist_ok=True)

    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff",
        height=original_h,
        width=original_w,
        count=1,
        dtype="uint8",
        compress="lzw",
        nodata=None,
    )


    with rasterio.open(output_tif_path, "w", **out_profile) as dst:
        dst.write(labels.reshape(original_h, original_w), 1)


def run_spectral_clustering(
    source_tif_path,
    output_tif_path,
    n_clusters=5,
    n_landmarks=None,
    max_side=512,
    bands=None,
    sigma=None,
    random_state=42,
):
    """Run spectral clustering directly on a source TIF.

    Args:
        source_tif_path: input remote sensing TIF.
        output_tif_path: output result TIF (only this file is written).
        n_clusters: number of clusters.
        n_landmarks: Nystrom landmark count; auto when None.
        max_side: downsample longest side before clustering; None keeps original size.
        bands: band indices, e.g. [1, 2, 3]; defaults to first 3 bands.
        sigma: RBF sigma; auto-estimated when None.
        random_state: random seed.

    Returns:
        output_tif_path
    """
    data, h, w, profile, original_h, original_w = _read_source_tif(
        source_tif_path,
        bands=bands,
        max_side=max_side,
    )

    samples = np.transpose(data, (1, 2, 0)).reshape(-1, data.shape[0])
    print(f"Source: {source_tif_path}")
    print(f"Original size: {original_w} x {original_h}")
    print(f"Clustering size: {w} x {h}, samples: {samples.shape}")

    labels, embedding = spectral_cluster_samples(
        samples,
        n_clusters=n_clusters,
        n_landmarks=n_landmarks,
        sigma=sigma,
        random_state=random_state,
    )
    print(f"Cluster IDs: {np.unique(labels)}")
    print(f"Embedding: {embedding.shape}")

    labels_full = _upscale_labels(labels, h, w, original_h, original_w)
    _write_result_tif(output_tif_path, labels_full, profile, original_h, original_w)
    print(f"Saved: {output_tif_path}")

    return Path(output_tif_path)


if __name__ == "__main__":
    # Fill these parameters below, then run this file.
    SOURCE_TIF_PATH = r"E:\code_python\orbook\segment-anything\output\340881000096_2025_0.5m\tile_r000_c011.tif"
    OUTPUT_TIF_PATH = r"E:\code_python\orbook\segment-anything\output_mask_clustering_test\340881000096_2025_0.5m\tile_r000_c011_sp_clustering\tile_r000_c011_sp_clustering.tif"
    N_CLUSTERS = 5
    N_LANDMARKS = None
    MAX_SIDE = 512
    BANDS = None

    if SOURCE_TIF_PATH and OUTPUT_TIF_PATH:
        run_spectral_clustering(
            SOURCE_TIF_PATH,
            OUTPUT_TIF_PATH,
            n_clusters=N_CLUSTERS,
            n_landmarks=N_LANDMARKS,
            max_side=MAX_SIDE,
            bands=BANDS,
        )
    else:
        print("Please fill SOURCE_TIF_PATH and OUTPUT_TIF_PATH at the bottom of this file.")
