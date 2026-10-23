#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a DINOv2 patch-feature database from COCO-labeled TIFFs."""

import json
from pathlib import Path

import numpy as np

from dinov2_common import (
    build_global_category_map,
    decode_coco_label_map,
    l2_normalize_rows,
    load_dinov2_model,
    patch_majority_labels,
    read_rgb_tif,
    run_dinov2_patch_features,
)


def build_db(
    coco_dir,
    output_dir,
    model_path=None,
    device=None,
    model_input_size=518,
):
    """Build db_features.npy, db_labels.npy and category_map.json."""
    import json as _json

    coco_dir = Path(coco_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    coco_files = sorted(coco_dir.glob("*_coco.json"))
    if not coco_files:
        raise FileNotFoundError(f"no *_coco.json found in {coco_dir}")

    global_category_map = build_global_category_map(coco_files)
    print("Global categories:")
    for name, gid in sorted(global_category_map.items(), key=lambda item: item[1]):
        print(f"  {gid}: {name}")

    model, device = load_dinov2_model(model_path=model_path, device=device)
    print(f"Device: {device}")

    db_features = []
    db_labels = []
    image_stats = []

    for coco_file in coco_files:
        coco = _json.loads(coco_file.read_text(encoding="utf-8"))
        image_info = coco["images"][0]
        image_path = coco_dir / image_info["file_name"]
        if not image_path.exists():
            print(f"skip missing image: {image_path}")
            continue

        rgb = read_rgb_tif(image_path)
        patch_features, _ = run_dinov2_patch_features(
            model,
            rgb,
            device,
            model_input_size=model_input_size,
        )

        pixel_labels = decode_coco_label_map(coco, global_category_map)
        patch_labels = patch_majority_labels(pixel_labels, model_input_size)
        valid = patch_labels.ravel() >= 0

        feature_rows = patch_features.reshape(-1, patch_features.shape[-1])
        feature_rows = l2_normalize_rows(feature_rows[valid])

        db_features.append(feature_rows)
        db_labels.append(patch_labels.ravel()[valid])
        image_stats.append({
            "image": image_info["file_name"],
            "annotated_patches": int(valid.sum()),
            "annotated_ratio": float(valid.mean()),
        })
        print(f"{image_info['file_name']}: annotated patches={int(valid.sum())}")

    db_features = np.concatenate(db_features, axis=0).astype(np.float32)
    db_labels = np.concatenate(db_labels, axis=0).astype(np.int32)

    np.save(output_dir / "db_features.npy", db_features)
    np.save(output_dir / "db_labels.npy", db_labels)

    with open(output_dir / "category_map.json", "w", encoding="utf-8") as f:
        json.dump(
            {str(gid): name for name, gid in global_category_map.items()},
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(output_dir / "db_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_samples": int(len(db_labels)),
                "feature_dim": int(db_features.shape[1]),
                "images": image_stats,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    counts = {int(k): int(v) for k, v in zip(*np.unique(db_labels, return_counts=True))}
    print(f"\nSaved DB: {len(db_labels)} samples")
    print("Label counts:", counts)
    return output_dir


if __name__ == "__main__":
    COCO_DIR = r"E:\code_python\orbook\segment-anything\coco_tif"
    OUTPUT_DIR = r"E:\code_python\orbook\segment-anything\workspace5\db"
    MODEL_PATH = r"E:\code_python\orbook\segment-anything\workspace4\dinov2_vitl14_pretrain.pth"
    DEVICE = None

    build_db(
        coco_dir=COCO_DIR,
        output_dir=OUTPUT_DIR,
        model_path=MODEL_PATH,
        device=DEVICE,
    )
