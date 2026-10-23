#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Batch evaluation: predict every COCO object mask with DINOv2 + KNN.

Default mode is leave-one-image-out: the DB is built from the other images.
"""

import json
from pathlib import Path

import numpy as np

from dinov2_common import (
    build_global_category_map,
    decode_coco_label_map,
    l2_normalize_rows,
    load_dinov2_model,
    patch_any_mask,
    patch_majority_labels,
    read_rgb_tif,
    run_dinov2_patch_features,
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
    dists = cdist(query[None, :], db_features).ravel()
    top_idx = np.argsort(dists)[:k]
    neighbors = db_labels[top_idx]
    predicted = int(np.bincount(neighbors).argmax())
    return predicted, neighbors.tolist()


def load_coco_image_entries(
    coco_dir,
    model,
    device,
    global_category_map,
    model_input_size=518,
):
    """Compute DINOv2 features and patch labels for every COCO image."""
    import json as _json

    coco_dir = Path(coco_dir)
    coco_files = sorted(coco_dir.glob("*_coco.json"))
    entries = []

    for coco_file in coco_files:
        coco = _json.loads(coco_file.read_text(encoding="utf-8"))
        image_info = coco["images"][0]
        image_path = coco_dir / image_info["file_name"]
        rgb = read_rgb_tif(image_path)

        patch_features, _ = run_dinov2_patch_features(
            model,
            rgb,
            device,
            model_input_size=model_input_size,
        )
        patch_features = l2_normalize_rows(
            patch_features.reshape(-1, patch_features.shape[-1])
        ).reshape(patch_features.shape)
        pixel_labels = decode_coco_label_map(coco, global_category_map)
        patch_labels = patch_majority_labels(pixel_labels, model_input_size)

        entries.append({
            "coco_file": coco_file,
            "image_name": image_info["file_name"],
            "image": image_info,
            "coco": coco,
            "patch_features": patch_features,
            "patch_labels": patch_labels,
        })
        print(f"loaded {image_info['file_name']}")

    return entries


def evaluate_coco(
    coco_dir,
    model_path=None,
    device=None,
    exclude_mode="mask",
    k=3,
    model_input_size=518,
    output_json=None,
):
    """Run KNN evaluation on all COCO objects.

    exclude_mode:
      "none"  -> train on all data (self-match upper bound)
      "mask"  -> remove only the test annotation's own patches
      "image" -> remove the whole test image
    """
    import json as _json

    coco_dir = Path(coco_dir)
    coco_files = sorted(coco_dir.glob("*_coco.json"))
    global_category_map = build_global_category_map(coco_files)
    id_to_name = {gid: name for name, gid in global_category_map.items()}

    model, device = load_dinov2_model(model_path=model_path, device=device)
    print(f"Device: {device}")

    entries = load_coco_image_entries(
        coco_dir,
        model,
        device,
        global_category_map,
        model_input_size=model_input_size,
    )

    actual_list = []
    predicted_list = []
    skipped_no_patch = 0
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
            patch_mask = patch_any_mask(mask, model_input_size)
            selected = test["patch_features"][patch_mask]
            if len(selected) == 0:
                skipped_no_patch += 1
                continue

            train_feature_list = []
            train_label_list = []
            for other_index, other in enumerate(entries):
                features = other["patch_features"].reshape(
                    -1, other["patch_features"].shape[-1]
                )
                labels = other["patch_labels"].ravel()
                valid = labels >= 0

                if exclude_mode == "image" and other_index == test_index:
                    valid[:] = False
                elif exclude_mode == "mask" and other_index == test_index:
                    valid &= ~patch_mask.ravel()

                train_feature_list.append(features[valid])
                train_label_list.append(labels[valid])

            db_features = np.concatenate(train_feature_list, axis=0)
            db_labels = np.concatenate(train_label_list, axis=0)
            if len(db_labels) == 0:
                continue

            query = l2_normalize_rows(selected.mean(axis=0, keepdims=True))[0]
            predicted, _ = knn_majority(query, db_features, db_labels, k=k)

            actual_list.append(actual_id)
            predicted_list.append(predicted)
            records.append({
                "image": test["image_name"],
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
        mask_ = actual == cls_id
        count = int(mask_.sum())
        correct = int(((predicted == actual) & mask_).sum())
        per_class[id_to_name[cls_id]] = {
            "class_id": cls_id,
            "count": count,
            "correct": correct,
            "accuracy": correct / count if count else 0.0,
        }

    result = {
        "mode": exclude_mode,
        "k": k,
        "total_objects": total,
        "overall_accuracy": float((predicted == actual).mean()) if total else 0.0,
        "skipped_no_patch": skipped_no_patch,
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
    MODEL_PATH = r"E:\code_python\orbook\segment-anything\workspace4\dinov2_vitl14_pretrain.pth"
    DEVICE = None
    EXCLUDE_MODE = "mask"
    OUTPUT_JSON = r"E:\code_python\orbook\segment-anything\workspace5\db\eval_results.json"

    evaluate_coco(
        coco_dir=COCO_DIR,
        model_path=MODEL_PATH,
        device=DEVICE,
        exclude_mode=EXCLUDE_MODE,
        output_json=OUTPUT_JSON,
    )
