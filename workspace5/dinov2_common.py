#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared helpers for DINOv2 + COCO feature DB and KNN inference."""

from pathlib import Path

import cv2
import numpy as np

DINOV2_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
DINOV2_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

PATCH_SIZE = 14


def load_dinov2_model(model_path=None, device=None):
    """Load DINOv2 ViT-L/14 with torch hub or a local state dict."""
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14")
    if model_path:
        state = torch.load(model_path, map_location="cpu")
        if "state_dict" in state:
            state = state["state_dict"]
        if all(key.startswith("model.") for key in state):
            state = {key[len("model."):]: value for key, value in state.items()}
        model.load_state_dict(state)

    model.to(device).eval()
    return model, device


def read_rgb_tif(path):
    """Read a TIF as an HWC uint8 RGB array."""
    import rasterio

    with rasterio.open(path) as src:
        h, w = src.height, src.width
        if src.count >= 3:
            data = src.read([1, 2, 3])
        elif src.count == 1:
            band = src.read(1)
            data = np.stack([band, band, band])
        else:
            raise ValueError(f"unsupported band count: {src.count}")
    return np.transpose(data, (1, 2, 0)).astype(np.uint8)


def prepare_dinov2_input(rgb, model_input_size=518):
    """Resize and normalize image to DINOv2 input."""
    resized = cv2.resize(
        rgb,
        (model_input_size, model_input_size),
        interpolation=cv2.INTER_LINEAR,
    )
    normalized = resized.astype(np.float32) / 255.0
    normalized = (normalized - DINOV2_MEAN) / DINOV2_STD
    return np.transpose(normalized, (2, 0, 1))[np.newaxis, ...].astype(np.float32), resized


def run_dinov2_patch_features(model, rgb, device, model_input_size=518):
    """Return patch features as (grid, grid, 1024) plus resized RGB."""
    import torch

    x, resized = prepare_dinov2_input(rgb, model_input_size)
    x_tensor = torch.from_numpy(x).to(device)
    with torch.no_grad():
        outputs = model.forward_features(x_tensor)
        tokens = outputs["x_norm_patchtokens"].detach().cpu().numpy()

    grid = model_input_size // PATCH_SIZE
    return tokens[0].reshape(grid, grid, -1).astype(np.float32), resized


def l2_normalize_rows(features):
    """Normalize each row to unit length."""
    norm = np.linalg.norm(features, axis=-1, keepdims=True)
    return features / np.maximum(norm, 1e-10)


def patch_majority_labels(label_map, model_input_size=518):
    """Downsample a pixel label map to patch-grid majority labels."""
    grid = model_input_size // PATCH_SIZE
    resized = cv2.resize(
        label_map.astype(np.int32),
        (model_input_size, model_input_size),
        interpolation=cv2.INTER_NEAREST,
    )

    grid_map = np.full((grid, grid), -1, dtype=np.int32)
    block = resized.reshape(grid, PATCH_SIZE, grid, PATCH_SIZE)
    flat = block.transpose(0, 2, 1, 3).reshape(grid * grid, PATCH_SIZE * PATCH_SIZE)

    for i, row in enumerate(flat):
        values, counts = np.unique(row[row >= 0], return_counts=True)
        if len(values):
            grid_map.ravel()[i] = values[int(np.argmax(counts))]

    return grid_map


def patch_any_mask(mask, model_input_size=518):
    """Return patch-grid bool mask; a patch is active if it has any mask pixel."""
    grid = model_input_size // PATCH_SIZE
    resized = cv2.resize(
        mask.astype(np.uint8),
        (model_input_size, model_input_size),
        interpolation=cv2.INTER_NEAREST,
    )
    block = resized.reshape(grid, PATCH_SIZE, grid, PATCH_SIZE)
    return block.transpose(0, 2, 1, 3).reshape(grid, grid, -1).max(axis=-1) > 0


def build_global_category_map(coco_files):
    """Map category name -> global integer id across all COCO files."""
    import json

    global_map = {}
    for coco_file in sorted(coco_files):
        data = json.loads(Path(coco_file).read_text(encoding="utf-8"))
        for category in data.get("categories", []):
            name = category["name"]
            if name not in global_map:
                global_map[name] = len(global_map)
    return global_map


def decode_coco_label_map(coco_data, global_category_map):
    """Decode COCO annotations into a pixel label map (ignore=-1)."""
    image = coco_data["images"][0]
    h, w = image["height"], image["width"]
    local_name = {
        category["id"]: category["name"]
        for category in coco_data.get("categories", [])
    }

    label_map = np.full((h, w), -1, dtype=np.int32)
    for ann in coco_data.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        name = local_name[ann["category_id"]]
        global_id = global_category_map[name]

        mask = np.zeros((h, w), dtype=np.uint8)
        segmentation = ann["segmentation"]
        if isinstance(segmentation, list):
            for polygon in segmentation:
                points = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
                cv2.fillPoly(mask, [points], 1)
        else:
            import pycocotools.mask as mask_utils

            rle = mask_utils.frPyObjects(segmentation, h, w)
            decoded = mask_utils.decode(rle)
            mask = decoded.max(axis=2) if decoded.ndim == 3 else decoded
            mask = (mask > 0).astype(np.uint8)

        label_map[mask > 0] = global_id

    return label_map
