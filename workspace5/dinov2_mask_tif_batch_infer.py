#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Batch inference for a mask TIF that contains many instance masks.

Each non-zero value in the mask TIF is treated as one instance. Every instance
is predicted separately with DINOv2 features + KNN majority voting.
"""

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
from dinov2_mask_knn_infer import knn_majority


def load_mask_tif(mask_tif_path):
    """Read a mask TIF and its profile."""
    import rasterio

    with rasterio.open(mask_tif_path) as src:
        mask = src.read(1)
        profile = src.profile
    return np.asarray(mask), profile


def write_class_label_tif(output_tif_path, mask, results, profile):
    """Replace each instance value with its predicted global class id."""
    import rasterio

    output_tif_path = Path(output_tif_path)
    output_tif_path.parent.mkdir(parents=True, exist_ok=True)
    label_map = np.full(mask.shape, 255, dtype=np.uint8)
    for item in results:
        label_map[mask == item["instance_id"]] = item["predicted_class_id"]

    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        compress="lzw",
        nodata=255,
    )

    with rasterio.open(output_tif_path, "w", **out_profile) as dst:
        dst.write(label_map, 1)


def run_mask_tif_batch_infer(
    image_path,
    mask_tif_path,
    db_dir,
    model_path=None,
    device=None,
    k=3,
    model_input_size=518,
    output_json=None,
    output_label_tif=None,
):
    """Predict every instance in a mask TIF."""
    db_dir = Path(db_dir)
    db_features = np.load(db_dir / "db_features.npy")
    db_labels = np.load(db_dir / "db_labels.npy")
    category_map = json.loads((db_dir / "category_map.json").read_text(encoding="utf-8"))
    try:
        category_name = {int(key): value for key, value in category_map.items()}
    except ValueError:
        category_name = {int(value): key for key, value in category_map.items()}

    rgb = read_rgb_tif(image_path)
    mask, profile = load_mask_tif(mask_tif_path)
    if not mask.any():
        raise ValueError("mask tif is empty")

    model, device = load_dinov2_model(model_path=model_path, device=device)
    patch_features, _ = run_dinov2_patch_features(
        model,
        rgb,
        device,
        model_input_size=model_input_size,
    )

    instance_ids = sorted(int(v) for v in np.unique(mask) if v != 0)
    print(f"Instances found: {len(instance_ids)}")

    results = []
    for instance_id in instance_ids:
        binary = mask == instance_id
        patch_mask = patch_any_mask(binary, model_input_size)
        selected = patch_features[patch_mask]
        if len(selected) == 0:
            print(f"  instance {instance_id}: no patch selected, skipped")
            continue

        query = l2_normalize_rows(selected.mean(axis=0, keepdims=True))[0]
        predicted, neighbor_labels, distances = knn_majority(
            query,
            db_features,
            db_labels,
            k=k,
        )

        item = {
            "instance_id": instance_id,
            "pixel_count": int(binary.sum()),
            "patch_count": int(patch_mask.sum()),
            "predicted_class_id": int(predicted),
            "predicted_class_name": category_name[int(predicted)],
            "neighbor_labels": [int(x) for x in neighbor_labels],
            "distances": [float(x) for x in distances],
        }
        results.append(item)
        print(
            f"  instance {instance_id}: predicted "
            f"{item['predicted_class_name']} (labels={neighbor_labels.tolist()})"
        )

    result = {
        "image": Path(image_path).name,
        "mask_tif": Path(mask_tif_path).name,
        "k": k,
        "instances": results,
    }

    if output_json:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Saved results: {output_json}")

    if output_label_tif:
        write_class_label_tif(output_label_tif, mask, results, profile)
        print(f"Saved label tif: {output_label_tif}")

    return result


if __name__ == "__main__":
    IMAGE_PATH = r"E:\code_python\orbook\segment-anything\output\340881000096_2025_0.5m\tile_r001_c003.tif"
    MASK_PATH = r"E:\code_python\orbook\segment-anything\output_mask\340881000096_2025_0.5m\tile_r001_c003_segmentation.tif"
    DB_DIR = r"E:\code_python\orbook\segment-anything\workspace5\db"
    MODEL_PATH = r"E:\code_python\orbook\segment-anything\workspace4\dinov2_vitl14_pretrain.pth"
    DEVICE = None
    K = 3
    OUTPUT_JSON = r"E:\code_python\orbook\segment-anything\workspace5\db\mask_batch_results.json"
    OUTPUT_LABEL_TIF = r"E:\code_python\orbook\segment-anything\workspace5\db\mask_predicted_classes.tif"

    if IMAGE_PATH and MASK_PATH:
        run_mask_tif_batch_infer(
            IMAGE_PATH,
            MASK_PATH,
            DB_DIR,
            model_path=MODEL_PATH,
            device=DEVICE,
            k=K,
            output_json=OUTPUT_JSON,
            output_label_tif=OUTPUT_LABEL_TIF,
        )
    else:
        print("Please fill IMAGE_PATH and MASK_TIF_PATH at the bottom of this file.")
