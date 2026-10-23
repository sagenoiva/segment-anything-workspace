#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared helpers for SAM ViT-H encoder + COCO feature DB / KNN."""

from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SAM_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
SAM_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)

DEFAULT_MODEL_INPUT = 1024
DEFAULT_GRID = 64


def load_sam_model(ckpt_path, device=None):
    """Load SAM ViT-H image encoder."""
    import torch
    from segment_anything import sam_model_registry

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = sam_model_registry["vit_h"](checkpoint=str(ckpt_path))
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


def prepare_sam_input(rgb, model_input_size=1024):
    """Resize longest side, pad to square, and apply SAM normalization."""
    import torch

    h, w = rgb.shape[:2]
    scale = model_input_size / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    padded = np.zeros((model_input_size, model_input_size, 3), dtype=np.float32)
    padded[:new_h, :new_w] = resized.astype(np.float32)
    padded = (padded - SAM_MEAN) / SAM_STD
    tensor = np.transpose(padded, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    return torch.from_numpy(tensor)


def run_sam_image_features(model, rgb, device, model_input_size=1024, grid=64):
    """Return SAM ViT-H image features as (grid, grid, 256)."""
    import torch

    x = prepare_sam_input(rgb, model_input_size).to(device)
    with torch.no_grad():
        feats = model.image_encoder(x)
    return feats[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)


def l2_normalize_rows(features):
    """Normalize each row to unit length."""
    norm = np.linalg.norm(features, axis=-1, keepdims=True)
    return features / np.maximum(norm, 1e-10)


def patch_majority_labels(label_map, model_input_size=1024, grid=64):
    """Downsample a pixel label map to the SAM feature grid."""
    resized = cv2.resize(
        label_map.astype(np.int32),
        (model_input_size, model_input_size),
        interpolation=cv2.INTER_NEAREST,
    )
    block = model_input_size // grid
    out = np.full((grid, grid), -1, dtype=np.int32)
    blocks = resized.reshape(grid, block, grid, block)
    flat = blocks.transpose(0, 2, 1, 3).reshape(grid * grid, block * block)

    for i, row in enumerate(flat):
        values, counts = np.unique(row[row >= 0], return_counts=True)
        if len(values):
            out.ravel()[i] = values[int(np.argmax(counts))]

    return out


def patch_any_mask(mask, model_input_size=1024, grid=64):
    """Return bool mask on the SAM feature grid."""
    resized = cv2.resize(
        mask.astype(np.uint8),
        (model_input_size, model_input_size),
        interpolation=cv2.INTER_NEAREST,
    )
    block = model_input_size // grid
    blocks = resized.reshape(grid, block, grid, block)
    return blocks.transpose(0, 2, 1, 3).reshape(grid, grid, -1).max(axis=-1) > 0


def build_global_category_map(coco_files):
    """Map category name -> global integer id across COCO files."""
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
