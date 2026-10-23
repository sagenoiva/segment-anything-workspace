#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Infer class for every mask instance using raw-RGB + DINOv2 + SAM voting.

Training data: coco_tif (COCO-labeled tiles).
Inference data: source tiles + *_segmentation.tif + *_features.npy (SAM features).
"""

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "workspace5"))

from dinov2_common import (  # noqa: E402
    load_dinov2_model,
    patch_any_mask as dino_patch_any_mask,
    patch_majority_labels as dino_patch_majority_labels,
    run_dinov2_patch_features,
)
from sam_common import (  # noqa: E402
    build_global_category_map,
    decode_coco_label_map,
    l2_normalize_rows,
    patch_any_mask as sam_patch_any_mask,
    patch_majority_labels as sam_patch_majority_labels,
    read_rgb_tif,
)


def knn_majority(query, db_features, db_labels, k=3):
    """Return (predicted_label, neighbor_labels)."""
    from scipy.spatial.distance import cdist

    k = max(1, min(k, len(db_labels)))
    dists = cdist(query[None, :], db_features, metric="euclidean").ravel()
    top_idx = np.argsort(dists)[:k]
    neighbors = db_labels[top_idx]
    predicted = int(np.bincount(neighbors).argmax())
    return predicted, neighbors.tolist()


def majority_vote(votes, priority=("raw_rgb", "dinov2", "sam")):
    """Return (label, is_tie)."""
    counts = Counter(votes.values())
    max_count = max(counts.values())
    winners = [label for label, count in counts.items() if count == max_count]
    if len(winners) == 1:
        return winners[0], False
    for name in priority:
        label = votes[name]
        if label in winners:
            return label, True
    return winners[0], True


def build_databases(
    coco_dir,
    mask_feature_dir,
    model_path=None,
    device=None,
):
    """Build raw-RGB, DINOv2 and SAM feature databases from coco_tif."""
    coco_dir = Path(coco_dir)
    mask_feature_dir = Path(mask_feature_dir)
    coco_files = sorted(coco_dir.glob("*_coco.json"))
    global_category_map = build_global_category_map(coco_files)

    model, device = load_dinov2_model(model_path=model_path, device=device)
    print(f"DINOv2 device: {device}")

    db = {
        "raw_rgb": {"features": [], "labels": []},
        "dinov2": {"features": [], "labels": []},
        "sam": {"features": [], "labels": []},
    }

    for coco_file in coco_files:
        coco = json.loads(coco_file.read_text(encoding="utf-8"))
        image_info = coco["images"][0]
        image_path = coco_dir / image_info["file_name"]
        stem = Path(image_info["file_name"]).stem
        rgb = read_rgb_tif(image_path)
        label_map = decode_coco_label_map(coco, global_category_map)

        # Raw RGB pixels
        labels = label_map.ravel()
        pixels = rgb.reshape(-1, 3).astype(np.float32) / 255.0
        valid = labels >= 0
        db["raw_rgb"]["features"].append(pixels[valid])
        db["raw_rgb"]["labels"].append(labels[valid])

        # DINOv2 patch features
        dino_features, _ = run_dinov2_patch_features(
            model,
            rgb,
            device,
            model_input_size=518,
        )
        dino_labels = dino_patch_majority_labels(label_map, model_input_size=518)
        dino_labels_flat = dino_labels.ravel()
        dino_valid = dino_labels_flat >= 0
        dino_flat = dino_features.reshape(-1, dino_features.shape[-1])
        db["dinov2"]["features"].append(
            l2_normalize_rows(dino_flat[dino_valid])
        )
        db["dinov2"]["labels"].append(dino_labels_flat[dino_valid])

        # SAM features saved by the tiling pipeline
        sam_feature_path = mask_feature_dir / f"{stem}_features.npy"
        sam_features = np.load(sam_feature_path)
        if sam_features.ndim == 4:
            sam_features = sam_features[0]
        sam_features = np.transpose(sam_features, (1, 2, 0))
        sam_labels = sam_patch_majority_labels(
            label_map,
            model_input_size=1024,
            grid=64,
        )
        sam_labels_flat = sam_labels.ravel()
        sam_valid = sam_labels_flat >= 0
        sam_flat = sam_features.reshape(-1, sam_features.shape[-1])
        db["sam"]["features"].append(l2_normalize_rows(sam_flat[sam_valid]))
        db["sam"]["labels"].append(sam_labels_flat[sam_valid])

        print(
            f"  {image_info['file_name']}: "
            f"raw={int(valid.sum())} dino={int(dino_valid.sum())} sam={int(sam_valid.sum())}"
        )

    for name in db:
        db[name]["features"] = np.concatenate(db[name]["features"], axis=0).astype(np.float32)
        db[name]["labels"] = np.concatenate(db[name]["labels"], axis=0).astype(np.int32)
        print(f"DB {name}: {db[name]['features'].shape}")

    return db, global_category_map, model, device


def infer_one_tile(
    source_tif_path,
    mask_tif_path,
    sam_feature_path,
    db,
    model,
    device,
    k=3,
):
    """Infer classes for all instances in one tile."""
    import rasterio

    rgb = read_rgb_tif(source_tif_path)
    with rasterio.open(mask_tif_path) as src:
        mask = src.read(1)
        profile = src.profile

    dino_features, _ = run_dinov2_patch_features(
        model,
        rgb,
        device,
        model_input_size=518,
    )

    sam_features = np.load(sam_feature_path)
    if sam_features.ndim == 4:
        sam_features = sam_features[0]
    sam_features = np.transpose(sam_features, (1, 2, 0))

    instance_ids = sorted(int(v) for v in np.unique(mask) if v >= 0)
    results = []
    label_map = np.full(mask.shape, 255, dtype=np.uint8)

    for instance_id in instance_ids:
        binary = mask == instance_id

        raw_query = rgb[binary].mean(axis=0).astype(np.float32) / 255.0
        raw_pred, _ = knn_majority(
            raw_query,
            db["raw_rgb"]["features"],
            db["raw_rgb"]["labels"],
            k=k,
        )

        dino_mask = dino_patch_any_mask(binary, model_input_size=518)
        dino_selected = dino_features[dino_mask]
        if len(dino_selected) == 0:
            dino_pred = raw_pred
        else:
            dino_query = l2_normalize_rows(
                dino_selected.mean(axis=0, keepdims=True)
            )[0]
            dino_pred, _ = knn_majority(
                dino_query,
                db["dinov2"]["features"],
                db["dinov2"]["labels"],
                k=k,
            )

        sam_mask = sam_patch_any_mask(binary, model_input_size=1024, grid=64)
        sam_selected = sam_features[sam_mask]
        if len(sam_selected) == 0:
            sam_pred = raw_pred
        else:
            sam_query = l2_normalize_rows(
                sam_selected.mean(axis=0, keepdims=True)
            )[0]
            sam_pred, _ = knn_majority(
                sam_query,
                db["sam"]["features"],
                db["sam"]["labels"],
                k=k,
            )

        votes = {"raw_rgb": int(raw_pred), "dinov2": int(dino_pred), "sam": int(sam_pred)}
        final_pred, is_tie = majority_vote(votes)
        label_map[binary] = final_pred
        results.append({
            "instance_id": instance_id,
            "pixel_count": int(binary.sum()),
            "votes": votes,
            "final_class_id": int(final_pred),
            "tie": bool(is_tie),
        })

    return results, label_map, profile


def run_inference(
    source_dir,
    mask_feature_dir,
    coco_dir,
    output_dir,
    model_path=None,
    device=None,
    k=3,
    limit=None,
):
    """Run voting inference for all tiles in source_dir."""
    import rasterio

    source_dir = Path(source_dir)
    mask_feature_dir = Path(mask_feature_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    db, global_category_map, model, device = build_databases(
        coco_dir,
        mask_feature_dir,
        model_path=model_path,
        device=device,
    )
    id_to_name = {gid: name for name, gid in global_category_map.items()}

    source_tifs = sorted(source_dir.glob("*.tif"))
    if limit is not None:
        source_tifs = source_tifs[:limit]

    all_results = []
    for source_tif in source_tifs:
        stem = source_tif.stem
        mask_tif = mask_feature_dir / f"{stem}_segmentation.tif"
        sam_feature = mask_feature_dir / f"{stem}_features.npy"
        if not mask_tif.exists() or not sam_feature.exists():
            print(f"skip missing mask/features: {stem}")
            continue

        results, label_map, profile = infer_one_tile(
            source_tif,
            mask_tif,
            sam_feature,
            db,
            model,
            device,
            k=k,
        )

        out_profile = profile.copy()
        out_profile.update(
            driver="GTiff",
            count=1,
            dtype="uint8",
            compress="lzw",
            nodata=255,
        )
        out_tif = output_dir / f"{stem}_predicted_classes.tif"
        with rasterio.open(out_tif, "w", **out_profile) as dst:
            dst.write(label_map, 1)

        for item in results:
            item["image"] = source_tif.name
            item["final_class_name"] = id_to_name[item["final_class_id"]]
        all_results.extend(results)
        print(f"{stem}: {len(results)} instances -> {out_tif}")

    output_json = output_dir / "predictions.json"
    output_json.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved predictions: {output_json}")
    return all_results


if __name__ == "__main__":
    SOURCE_DIR = r"E:\code_python\orbook\segment-anything\output\340881000096_2025_0.5m"
    MASK_FEATURE_DIR = r"E:\code_python\orbook\segment-anything\output_mask\340881000096_2025_0.5m"
    COCO_DIR = r"E:\code_python\orbook\segment-anything\coco_tif"
    OUTPUT_DIR = r"E:\code_python\orbook\segment-anything\workspace6\infer_results"
    MODEL_PATH = r"E:\code_python\orbook\segment-anything\workspace4\dinov2_vitl14_pretrain.pth"
    DEVICE = None
    K = 3
    LIMIT = None

    run_inference(
        SOURCE_DIR,
        MASK_FEATURE_DIR,
        COCO_DIR,
        OUTPUT_DIR,
        model_path=MODEL_PATH,
        device=DEVICE,
        k=K,
        limit=LIMIT,
    )
