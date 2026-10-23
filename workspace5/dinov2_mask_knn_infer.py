#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DINOv2 + COCO DB + KNN inference for one image + mask."""

import json
from pathlib import Path

import numpy as np

from dinov2_common import (
    l2_normalize_rows,
    load_dinov2_model,
    patch_any_mask,
    read_rgb_tif,
    run_dinov2_patch_features,
)


def load_binary_mask(mask_path):
    """Load a mask from .npy/.png/.tif into bool array."""
    mask_path = Path(mask_path)
    suffix = mask_path.suffix.lower()

    if suffix == ".npy":
        mask = np.load(mask_path)
    elif suffix == ".tif" or suffix == ".tiff":
        import rasterio

        with rasterio.open(mask_path) as src:
            mask = src.read(1)
    else:
        import cv2

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"cannot read mask: {mask_path}")

    return np.asarray(mask) > 0


def knn_majority(query_feature, db_features, db_labels, k=3):
    """Return (predicted_label, neighbor_labels, distances)."""
    from scipy.spatial.distance import cdist

    k = max(1, min(k, len(db_labels)))
    dists = cdist(query_feature[None, :], db_features, metric="euclidean").ravel()
    top_idx = np.argsort(dists)[:k]
    neighbor_labels = db_labels[top_idx]
    predicted = int(np.bincount(neighbor_labels).argmax())
    return predicted, neighbor_labels, dists[top_idx]


def predict_mask_class(
    image_path,
    mask_path,
    db_dir,
    model_path=None,
    device=None,
    k=3,
    model_input_size=518,
):
    """Predict one mask's class using DINOv2 features + DB KNN."""
    db_dir = Path(db_dir)
    db_features = np.load(db_dir / "db_features.npy")
    db_labels = np.load(db_dir / "db_labels.npy")
    category_map = json.loads((db_dir / "category_map.json").read_text(encoding="utf-8"))
    try:
        category_name = {int(k): v for k, v in category_map.items()}
    except ValueError:
        category_name = {int(v): k for k, v in category_map.items()}

    rgb = read_rgb_tif(image_path)
    mask = load_binary_mask(mask_path)
    if not mask.any():
        raise ValueError("mask is empty")

    model, device = load_dinov2_model(model_path=model_path, device=device)
    patch_features, _ = run_dinov2_patch_features(
        model,
        rgb,
        device,
        model_input_size=model_input_size,
    )

    patch_mask = patch_any_mask(mask, model_input_size)
    selected = patch_features[patch_mask]
    selected = l2_normalize_rows(selected)
    query = l2_normalize_rows(selected.mean(axis=0, keepdims=True))[0]

    predicted, neighbor_labels, distances = knn_majority(
        query,
        db_features,
        db_labels,
        k=k,
    )

    print(f"Patch features inside mask: {len(selected)}")
    print(f"Nearest {len(neighbor_labels)}: labels={neighbor_labels.tolist()} dist={distances.tolist()}")
    print(f"Predicted class id: {predicted} -> {category_name[predicted]}")

    return {
        "predicted_class_id": predicted,
        "predicted_class_name": category_name[predicted],
        "neighbor_labels": neighbor_labels.tolist(),
        "distances": distances.tolist(),
    }


if __name__ == "__main__":
    IMAGE_PATH = r"E:\code_python\orbook\segment-anything\output\340881000096_2025_0.5m\tile_r001_c003.tif"
    MASK_PATH = r"E:\code_python\orbook\segment-anything\output_mask\340881000096_2025_0.5m\tile_r001_c003_segmentation.tif"
    DB_DIR = r"E:\code_python\orbook\segment-anything\workspace5\db"
    MODEL_PATH = r"E:\code_python\orbook\segment-anything\workspace4\dinov2_vitl14_pretrain.pth"
    DEVICE = None
    K = 3

    if IMAGE_PATH and MASK_PATH:
        result = predict_mask_class(
            IMAGE_PATH,
            MASK_PATH,
            DB_DIR,
            model_path=MODEL_PATH,
            device=DEVICE,
            k=K,
        )
        print(result)
    else:
        print("Please fill IMAGE_PATH and MASK_PATH at the bottom of this file.")
