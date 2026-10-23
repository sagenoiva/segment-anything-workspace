#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Raw-RGB baseline: KNN on original image pixels, same protocol as SAM/DINO eval.

Each COCO object mask is used as the query. The query feature is the mean RGB
inside the mask; the DB contains annotated pixels from all other masks/images.
"""

import json
from pathlib import Path

import numpy as np

from sam_common import (
    build_global_category_map,
    decode_coco_label_map,
    read_rgb_tif,
)


def segmentation_to_mask(annotation, h, w):
    """Decode one COCO annotation into a boolean mask."""
    import cv2

    mask = np.zeros((h, w), dtype=np.uint8)
    segmentation = annotation["segmentation"]

    if isinstance(segmentation, list):
        for polygon in segmentation:
            points = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
            cv2.fillPoly(mask, [points], 1)
    else:
        import pycocotools.mask as mask_utils

        rle = mask_utils.frPyObjects(segmentation, h, w)
        decoded = mask_utils.decode(rle)
        decoded = decoded.max(axis=2) if decoded.ndim == 3 else decoded
        mask = (decoded > 0).astype(np.uint8)

    return mask > 0


def knn_majority(query, db_features, db_labels, k=3):
    """Return (predicted_label, neighbor_labels)."""
    from scipy.spatial.distance import cdist

    k = max(1, min(k, len(db_labels)))
    dists = cdist(query[None, :], db_features, metric="euclidean").ravel()
    top_idx = np.argsort(dists)[:k]
    neighbors = db_labels[top_idx]
    predicted = int(np.bincount(neighbors).argmax())
    return predicted, neighbors.tolist()


def load_entries(coco_dir):
    """Load RGB images and per-pixel COCO label maps."""
    coco_dir = Path(coco_dir)
    coco_files = sorted(coco_dir.glob("*_coco.json"))
    global_category_map = build_global_category_map(coco_files)
    entries = []

    for coco_file in coco_files:
        coco = json.loads(coco_file.read_text(encoding="utf-8"))
        image_info = coco["images"][0]
        image_path = coco_dir / image_info["file_name"]
        rgb = read_rgb_tif(image_path).astype(np.float32)
        label_map = decode_coco_label_map(coco, global_category_map)

        entries.append({
            "coco": coco,
            "image": image_info,
            "rgb": rgb,
            "label_map": label_map,
        })
        print(f"loaded {image_info['file_name']}")

    return entries, global_category_map


def evaluate_raw_rgb(
    coco_dir,
    k=3,
    exclude_mode="mask",
    output_json=None,
    rgb_scale=255.0,
):
    """Evaluate raw-RGB KNN with leave-one-mask-out by default."""
    entries, global_category_map = load_entries(coco_dir)
    id_to_name = {gid: name for name, gid in global_category_map.items()}

    actual_list = []
    predicted_list = []
    skipped_empty = 0
    confusion = {}
    records = []

    for test_index, test in enumerate(entries):
        local_id_to_name = {
            cat["id"]: cat["name"] for cat in test["coco"]["categories"]
        }
        h, w = test["image"]["height"], test["image"]["width"]

        for ann in test["coco"]["annotations"]:
            actual_name = local_id_to_name[ann["category_id"]]
            actual_id = global_category_map[actual_name]

            mask = segmentation_to_mask(ann, h, w)
            if not mask.any():
                skipped_empty += 1
                continue

            query = test["rgb"][mask].mean(axis=0) / rgb_scale

            train_rgb_list = []
            train_label_list = []
            for other_index, other in enumerate(entries):
                labels = other["label_map"].ravel()
                pixels = other["rgb"].reshape(-1, 3) / rgb_scale
                valid = labels >= 0

                if exclude_mode == "image" and other_index == test_index:
                    valid[:] = False
                elif exclude_mode == "mask" and other_index == test_index:
                    valid &= ~mask.ravel()

                train_rgb_list.append(pixels[valid])
                train_label_list.append(labels[valid])

            db_features = np.concatenate(train_rgb_list, axis=0)
            db_labels = np.concatenate(train_label_list, axis=0)
            if len(db_labels) == 0:
                continue

            predicted, _ = knn_majority(query, db_features, db_labels, k=k)
            actual_list.append(actual_id)
            predicted_list.append(predicted)
            records.append({
                "image": test["image"]["file_name"],
                "ann_id": int(ann["id"]),
                "actual": int(actual_id),
                "predicted": int(predicted),
            })
            confusion.setdefault(actual_id, {}).setdefault(predicted, 0)
            confusion[actual_id][predicted] += 1

    actual = np.asarray(actual_list, dtype=np.int32)
    predicted = np.asarray(predicted_list, dtype=np.int32)
    total = len(actual)

    per_class = {}
    for cls_id in sorted(set(actual.tolist())):
        cls_mask = actual == cls_id
        count = int(cls_mask.sum())
        correct = int(((predicted == actual) & cls_mask).sum())
        per_class[id_to_name[cls_id]] = {
            "class_id": cls_id,
            "count": count,
            "correct": correct,
            "accuracy": correct / count if count else 0.0,
        }

    result = {
        "mode": f"raw_rgb_{exclude_mode}",
        "k": k,
        "encoder": "raw_rgb",
        "total_objects": total,
        "overall_accuracy": float((predicted == actual).mean()) if total else 0.0,
        "skipped_empty": skipped_empty,
        "per_class": per_class,
        "confusion": confusion,
        "records": records,
    }

    print(json.dumps(
        {key: value for key, value in result.items() if key != "records"},
        ensure_ascii=False,
        indent=2,
    ))

    if output_json:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Saved results: {output_path}")

    return result


if __name__ == "__main__":
    COCO_DIR = r"E:\code_python\orbook\segment-anything\coco_tif"
    EXCLUDE_MODE = "mask"
    K = 3
    OUTPUT_JSON = r"E:\code_python\orbook\segment-anything\workspace6\eval_results_raw_rgb.json"

    evaluate_raw_rgb(
        coco_dir=COCO_DIR,
        k=K,
        exclude_mode=EXCLUDE_MODE,
        output_json=OUTPUT_JSON,
    )
