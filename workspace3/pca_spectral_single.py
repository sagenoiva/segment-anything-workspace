#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pca_spectral_single.py

Single-image test: PCA on ViT encoder features, then spectral clustering.
Only one result GeoTIFF is written. Parameters are function arguments.
"""

from pathlib import Path

import cv2
import numpy as np


def load_features(features_path):
    """Load a *_features.npy and return a (C, H, W) float32 array."""
    features = np.load(features_path)
    if features.ndim == 4:
        if features.shape[0] != 1:
            raise ValueError(f"features batch must be 1, got {features.shape[0]}")
        features = features[0]
    if features.ndim != 3:
        raise ValueError(f"unsupported features shape: {features.shape}")
    return features.astype(np.float32)


def upsample_features(features, target_h, target_w):
    """Upsample features to the source TIFF size."""
    from scipy.ndimage import zoom

    _, h, w = features.shape
    return zoom(
        features,
        (1, target_h / h, target_w / w),
        order=1,
        mode="reflect",
    ).astype(np.float32)


def read_source_meta(source_tif_path):
    """Read source TIF profile and size."""
    import rasterio

    with rasterio.open(source_tif_path) as src:
        return src.height, src.width, src.profile


def pca_reduce(samples, n_components=32):
    """Reduce feature dimension with PCA using eigendecomposition."""
    samples = np.asarray(samples, dtype=np.float64)
    n_components = min(int(n_components), samples.shape[1])

    mean = samples.mean(axis=0, keepdims=True)
    centered = samples - mean
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)

    idx = np.argsort(eigvals)[-n_components:][::-1]
    components = eigvecs[:, idx]
    reduced = centered @ components
    explained = float(eigvals[idx].sum() / max(eigvals.sum(), 1e-12))

    return reduced.astype(np.float32), explained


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
    """Approximate spectral clustering (Nystrom) on PCA-reduced samples."""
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


def write_result_tif(output_tif_path, labels, profile):
    """Write only the result GeoTIFF with the source georeference."""
    import rasterio

    output_tif_path = Path(output_tif_path)
    output_tif_path.parent.mkdir(parents=True)
    h, w = labels.shape
    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="uint8",
        compress="lzw",
        nodata=None,
    )

    with rasterio.open(output_tif_path, "w", **out_profile) as dst:
        dst.write(labels, 1)


def run_pca_spectral(
    features_path,
    source_tif_path,
    output_tif_path,
    n_clusters=5,
    n_components=32,
    n_landmarks=None,
    sigma=None,
    random_state=42,
):
    """PCA + spectral clustering on one features.npy, save one result TIF.

    Args:
        features_path: *_features.npy path.
        source_tif_path: original TIF used for size and georeference.
        output_tif_path: output TIF path.
        n_clusters: number of clusters.
        n_components: number of PCA components.
        n_landmarks: Nystrom landmark count; auto when None.
        sigma: RBF sigma; auto-estimated when None.
        random_state: random seed.

    Returns:
        output_tif_path
    """
    features_path = Path(features_path)
    source_tif_path = Path(source_tif_path)

    features = load_features(features_path)
    source_h, source_w, profile = read_source_meta(source_tif_path)
    features = upsample_features(features, source_h, source_w)

    samples = np.transpose(features, (1, 2, 0)).reshape(-1, features.shape[0])
    reduced, explained = pca_reduce(samples, n_components=n_components)
    print(f"Source size: {source_w} x {source_h}")
    print(f"Features: {features.shape}, samples: {samples.shape}")
    print(f"PCA reduced: {reduced.shape}, explained={explained:.4f}")

    labels, embedding = spectral_cluster_samples(
        reduced,
        n_clusters=n_clusters,
        n_landmarks=n_landmarks,
        sigma=sigma,
        random_state=random_state,
    )
    labels = labels.reshape(source_h, source_w)
    print(f"Cluster IDs: {np.unique(labels)}")
    print(f"Embedding: {embedding.shape}")

    write_result_tif(output_tif_path, labels, profile)
    print(f"Saved: {output_tif_path}")

    return Path(output_tif_path)

if __name__=="__main__":
    FEATURES_PATH = r"E:\code_python\orbook\segment-anything\output_mask\340881000096_2025_0.5m\tile_r000_c011_features.npy"
    SOURCE_TIF_PATH = r"E:\code_python\orbook\segment-anything\output\340881000096_2025_0.5m\tile_r000_c011.tif"
    OUTPUT_DIR = r"E:\code_python\orbook\segment-anything\output_mask_clustering_test\tile_r000_c011_sp_clustering.tif"
    N_CLUSTERS = 5

    run_pca_spectral(
    features_path=FEATURES_PATH,
    source_tif_path=SOURCE_TIF_PATH,
    output_tif_path=OUTPUT_DIR,
    n_clusters=5,
    n_components=32,
    n_landmarks=None,
    sigma=None,
    random_state=42,
)