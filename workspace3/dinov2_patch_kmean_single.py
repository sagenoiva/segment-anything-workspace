#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""dinov2_patch_kmean_single.py

Single-image DINOv2 patch-token clustering with:
- L2 normalization
- PCA dimensionality reduction
- KMeans
- optional black/background patch masking
"""

from pathlib import Path

import cv2
import numpy as np

DINOV2_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
DINOV2_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def read_rgb_tif(path):
    """Read a TIF as (3, H, W) uint8 plus profile."""
    import rasterio

    with rasterio.open(path) as src:
        profile = src.profile
        h, w = src.height, src.width
        if src.count >= 3:
            data = src.read([1, 2, 3])
        elif src.count == 1:
            band = src.read(1)
            data = np.stack([band, band, band])
        else:
            raise ValueError(f"unsupported band count: {src.count}")
    return data.astype(np.uint8), h, w, profile


def resize_full_image(rgb, model_input_size=518):
    """Resize the full image to DINOv2 input size."""
    return cv2.resize(
        rgb,
        (model_input_size, model_input_size),
        interpolation=cv2.INTER_LINEAR,
    )


def prepare_dinov2_input(rgb, model_input_size=518):
    """Resize and normalize the full image for DINOv2."""
    resized = resize_full_image(rgb, model_input_size)
    normalized = resized.astype(np.float32) / 255.0
    normalized = (normalized - DINOV2_MEAN) / DINOV2_STD
    return np.transpose(normalized, (2, 0, 1))[np.newaxis, ...].astype(np.float32)


def compute_patch_brightness(rgb_resized, patch_size=14):
    """Return per-patch mean brightness, shape (n_patches,)."""
    gray = rgb_resized.mean(axis=2).astype(np.float32)
    h, w = gray.shape
    grid = h // patch_size
    patch = gray.reshape(grid, patch_size, grid, patch_size).mean(axis=(1, 3))
    return patch.ravel()


def run_torch_model(model, x_tensor):
    """Run DINOv2 with PyTorch and return normalized patch tokens."""
    import torch

    with torch.no_grad():
        outputs = model.forward_features(x_tensor)
        return outputs["x_norm_patchtokens"].detach().cpu().numpy()


def l2_normalize(features):
    """Normalize each feature vector to unit length."""
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norm, 1e-10)


def pca_reduce(features, n_components=64):
    """PCA reduction via eigendecomposition."""
    features = features.astype(np.float64)
    n_components = min(int(n_components), features.shape[1])

    mean = features.mean(axis=0, keepdims=True)
    centered = features - mean
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)

    idx = np.argsort(eigvals)[-n_components:][::-1]
    reduced = centered @ eigvecs[:, idx]
    explained = float(eigvals[idx].sum() / max(eigvals.sum(), 1e-12))
    return reduced.astype(np.float32), explained


def kmeans_features(features, n_clusters, random_state=42):
    """Run KMeans on reduced features."""
    n_clusters = max(1, min(n_clusters, features.shape[0]))
    np.random.seed(random_state)

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        0.2,
    )
    _, labels, centers = cv2.kmeans(
        features.astype(np.float32),
        n_clusters,
        None,
        criteria,
        5,
        cv2.KMEANS_PP_CENTERS,
    )
    return labels.ravel().astype(np.uint8), centers


def write_result_tif(output_tif_path, labels, profile):
    """Write the final label map as a single GeoTIFF."""
    import rasterio

    output_tif_path = Path(output_tif_path)
    output_tif_path.parent.mkdir(parents=True, exist_ok=True)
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


def run_dinov2_patch_kmean(
    input_tif_path,
    output_tif_path,
    n_clusters=5,
    n_components=64,
    black_threshold=15,
    model_path=None,
    device=None,
    model_input_size=518,
    random_state=42,
):
    """Run DINOv2 patch tokens -> L2 -> PCA -> KMeans on one image.

    Args:
        input_tif_path: input TIF.
        output_tif_path: output label GeoTIFF.
        n_clusters: number of KMeans clusters.
        n_components: PCA component count.
        black_threshold: patch brightness below this becomes background 0;
            set None to disable masking.
        model_path: optional local DINOv2 state dict path; None uses torch.hub.
        device: "cuda" or "cpu"; auto when None.
        model_input_size: DINOv2 input side length, default 518.
        random_state: random seed.

    Returns:
        output_tif_path
    """
    import torch
    from scipy.ndimage import zoom

    input_tif_path = Path(input_tif_path)
    output_tif_path = Path(output_tif_path)

    data, source_h, source_w, profile = read_rgb_tif(input_tif_path)
    rgb = np.transpose(data, (1, 2, 0))
    rgb_resized = resize_full_image(rgb, model_input_size)
    x = prepare_dinov2_input(rgb, model_input_size)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14")
    if model_path:
        state_dict = torch.load(model_path, map_location="cpu")
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        model.load_state_dict(state_dict)
    model.to(device).eval()

    x_tensor = torch.from_numpy(x).to(device)
    patch_features = run_torch_model(model, x_tensor)[0]
    print(f"Patch features: {patch_features.shape}")

    grid = model_input_size // 14
    labels_flat = np.zeros(patch_features.shape[0], dtype=np.uint8)

    if black_threshold is not None:
        brightness = compute_patch_brightness(rgb_resized)
        black = brightness < black_threshold
        valid = ~black
        print(f"Black/background patches: {int(black.sum())} / {len(black)}")
    else:
        valid = np.ones(patch_features.shape[0], dtype=bool)

    if valid.sum() >= n_clusters:
        features = l2_normalize(patch_features[valid])
        reduced, explained = pca_reduce(features, n_components=n_components)
        print(f"PCA reduced: {reduced.shape}, explained={explained:.4f}")

        labels_valid, centers = kmeans_features(
            reduced,
            n_clusters,
            random_state=random_state,
        )
        print(f"Cluster IDs (valid): {np.unique(labels_valid)}")
        print(f"Centers: {centers.shape}")

        labels_flat[valid] = labels_valid + 1
    else:
        print("Too few valid patches for clustering; all labels stay 0")

    label_map = labels_flat.reshape(grid, grid).astype(np.float32)
    if (grid, grid) != (source_h, source_w):
        label_map = zoom(
            label_map,
            (source_h / grid, source_w / grid),
            order=0,
        )
    label_map = np.round(label_map).astype(np.uint8)

    write_result_tif(output_tif_path, label_map, profile)
    print(f"Saved: {output_tif_path}")

    return output_tif_path


if __name__ == "__main__":
    INPUT_TIF_PATH = r"E:\code_python\orbook\segment-anything\output_mask\340881000096_2025_0.5m\tile_r000_c008_segmentation.tif"
    OUTPUT_TIF_PATH = r"E:\code_python\orbook\segment-anything\output_mask_clustering_test\res.tif"
    N_CLUSTERS = 5
    N_COMPONENTS = 64
    BLACK_THRESHOLD = 15
    MODEL_PATH = r"E:\code_python\orbook\segment-anything\workspace4\dinov2_vitl14_pretrain.pth"
    DEVICE = None

    if INPUT_TIF_PATH and OUTPUT_TIF_PATH:
        run_dinov2_patch_kmean(
            INPUT_TIF_PATH,
            OUTPUT_TIF_PATH,
            n_clusters=N_CLUSTERS,
            n_components=N_COMPONENTS,
            black_threshold=BLACK_THRESHOLD,
            model_path=MODEL_PATH,
            device=DEVICE,
        )
    else:
        print("Please fill INPUT_TIF_PATH and OUTPUT_TIF_PATH at the bottom of this file.")
