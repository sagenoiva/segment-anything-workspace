#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Select and evaluate a validation-optimal mixed-feature model ensemble."""

import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.merge import merge

from ensemble_field2_models import (
    load_model,
    predict_probabilities,
    write_raster,
)
from train_field2_amg_hsi_improved import grouped_stratified_split
from train_field2_mlp import multiclass_metrics, save_confusion_matrix


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=r"workspace13_train_test",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace13_train_test\best_ensemble",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    out_dir = Path(args.out_dir)
    map_dir = out_dir / "prediction_maps"
    class_dir = out_dir / "predicted_plots_by_class"
    map_dir.mkdir(parents=True, exist_ok=True)
    class_dir.mkdir(parents=True, exist_ok=True)

    base_train = np.load(root / "train_dataset" / "mask_features.npz")
    extended_train = np.load(
        root / "train_dataset" / "extended_features.npz"
    )
    base_test = np.load(
        root / "test_features" / "unlabeled_mask_features.npz"
    )
    extended_test = np.load(
        root / "test_features" / "extended_features.npz"
    )
    categories = base_train["labels"].astype(np.int64)
    groups = base_train["group_ids"].astype(np.int64)
    class_values = sorted(np.unique(categories).tolist())
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in categories],
        dtype=np.int64,
    )
    _, validation_groups, _ = grouped_stratified_split(
        groups,
        categories,
        0.2,
        args.seed,
    )
    validation_indices = np.where(
        np.isin(groups, list(validation_groups))
    )[0]

    model_specs = [
        (
            "hard",
            root
            / "improved_capacity"
            / "model"
            / "mlp_sam_hsi_dual_branch.pt",
            base_train["features"],
            base_test["features"],
        ),
        (
            "soft",
            root
            / "improved_soft_model"
            / "model"
            / "mlp_sam_hsi_soft_dual_branch.pt",
            base_train["features"],
            base_test["features"],
        ),
        (
            "mixup",
            root
            / "improved_soft_mixup"
            / "model"
            / "mlp_sam_hsi_soft_dual_branch.pt",
            base_train["features"],
            base_test["features"],
        ),
        (
            "extended_hard",
            root
            / "extended_hard_model"
            / "model"
            / "mlp_sam_hsi_dual_branch.pt",
            extended_train["features"],
            extended_test["features"],
        ),
        (
            "extended_soft_mixup",
            root
            / "extended_soft_mixup"
            / "model"
            / "mlp_sam_hsi_soft_dual_branch.pt",
            extended_train["features"],
            extended_test["features"],
        ),
    ]

    validation_probabilities = []
    test_probabilities = []
    names = []
    for name, model_path, train_features, test_features in model_specs:
        model, standardizer, checkpoint = load_model(model_path)
        if checkpoint["class_values"] != class_values:
            raise ValueError(f"{name}: class vocabulary mismatch")
        validation_probabilities.append(
            predict_probabilities(
                model,
                standardizer,
                train_features[validation_indices].astype(np.float32),
            )
        )
        test_probabilities.append(
            predict_probabilities(
                model,
                standardizer,
                test_features.astype(np.float32),
            )
        )
        names.append(name)
    validation_probabilities = np.stack(validation_probabilities)
    test_probabilities = np.stack(test_probabilities)

    candidates = []
    best = None
    for steps in itertools.product(range(11), repeat=len(names)):
        if sum(steps) != 10:
            continue
        weights = np.asarray(steps, dtype=np.float64) / 10.0
        probabilities = np.tensordot(
            weights,
            validation_probabilities,
            axes=(0, 0),
        )
        metrics = multiclass_metrics(
            labels[validation_indices],
            probabilities.argmax(axis=1),
            class_values,
        )
        row = {
            "weights": {
                name: float(weight)
                for name, weight in zip(names, weights)
            },
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
        }
        candidates.append(row)
        score = (metrics["macro_f1"], metrics["balanced_accuracy"])
        if best is None or score > best[0]:
            best = (score, row, weights)
    selected = best[1]
    selected_weights = best[2]
    selected_metrics = multiclass_metrics(
        labels[validation_indices],
        np.tensordot(
            selected_weights,
            validation_probabilities,
            axes=(0, 0),
        ).argmax(axis=1),
        class_values,
    )
    save_confusion_matrix(
        np.asarray(selected_metrics["confusion_matrix"]),
        class_values,
        out_dir / "validation_confusion_matrix.png",
    )
    top_candidates = sorted(
        candidates,
        key=lambda row: (
            row["macro_f1"],
            row["balanced_accuracy"],
        ),
        reverse=True,
    )[:20]
    (out_dir / "validation_weight_search.json").write_text(
        json.dumps(
            {
                "selected_weights": selected["weights"],
                "selected_metrics": selected_metrics,
                "top_20": top_candidates,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"selected={selected['weights']} "
        f"val_macro_f1={selected_metrics['macro_f1']:.4f}"
    )

    test_combined = np.tensordot(
        selected_weights,
        test_probabilities,
        axes=(0, 0),
    )
    predicted_indices = test_combined.argmax(axis=1)
    predicted_categories = np.asarray(
        [class_values[int(index)] for index in predicted_indices],
        dtype=np.int64,
    )
    confidence = test_combined[
        np.arange(len(predicted_indices)),
        predicted_indices,
    ]
    mask_ids = base_test["mask_ids"].astype(np.int64)
    tile_indices = base_test["tile_indices"].astype(np.int64)
    feature_summary = json.loads(
        (
            root / "test_features" / "feature_summary.json"
        ).read_text(encoding="utf-8")
    )
    tile_names = feature_summary["tiles"]
    rows = []
    for index in range(len(predicted_categories)):
        rows.append(
            {
                "sample_index": index,
                "tile": tile_names[int(tile_indices[index])],
                "mask_id": int(mask_ids[index]),
                "predicted_category": int(predicted_categories[index]),
                "confidence": float(confidence[index]),
            }
        )
    with (out_dir / "all_predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_index",
                "tile",
                "mask_id",
                "predicted_category",
                "confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    rows_by_tile = {}
    for row in rows:
        rows_by_tile.setdefault(row["tile"], []).append(row)
    prediction_paths = []
    for tile_name in sorted(rows_by_tile):
        with rasterio.open(
            root / "test_input" / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            profile = source.profile.copy()
            shape = segmentation.shape
        prediction_map = np.zeros(shape, dtype=np.int16)
        for row in rows_by_tile[tile_name]:
            mask = segmentation == row["mask_id"]
            if not mask.any():
                raise ValueError(f"missing mask {row['mask_id']} in {tile_name}")
            prediction_map[mask] = row["predicted_category"]
        profile.update(
            driver="GTiff",
            dtype="int16",
            count=1,
            nodata=0,
            compress="deflate",
            predictor=2,
            BIGTIFF="IF_SAFER",
        )
        path = map_dir / f"{tile_name}_predicted_classes.tif"
        write_raster(path, prediction_map, profile)
        prediction_paths.append(path)

    datasets = [rasterio.open(path) for path in prediction_paths]
    try:
        mosaic, transform = merge(datasets, nodata=0, method="max")
        mosaic = mosaic[0].astype(np.int16)
        profile = datasets[0].profile.copy()
        profile.update(
            transform=transform,
            height=mosaic.shape[0],
            width=mosaic.shape[1],
            driver="GTiff",
            dtype="int16",
            count=1,
            nodata=0,
            compress="deflate",
            predictor=2,
            BIGTIFF="IF_SAFER",
        )
        write_raster(
            out_dir / "predicted_class_mosaic.tif",
            mosaic,
            profile,
        )
    finally:
        for dataset in datasets:
            dataset.close()

    predicted_counts = Counter(
        int(row["predicted_category"]) for row in rows
    )
    class_rows = []
    for class_value in class_values:
        binary = (mosaic == class_value).astype(np.uint8)
        binary_profile = profile.copy()
        binary_profile.update(dtype="uint8")
        path = class_dir / f"class_{class_value:03d}.tif"
        write_raster(path, binary, binary_profile)
        class_rows.append(
            {
                "category": int(class_value),
                "predicted_masks": int(predicted_counts[class_value]),
                "predicted_pixels": int(binary.sum()),
                "tif": str(path.relative_to(out_dir)),
            }
        )
    with (out_dir / "predicted_class_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "category",
                "predicted_masks",
                "predicted_pixels",
                "tif",
            ],
        )
        writer.writeheader()
        writer.writerows(class_rows)
    details = {
        "models": [
            {
                "name": name,
                "path": str(path.resolve()),
                "weight": selected["weights"][name],
            }
            for name, path, _, _ in model_specs
        ],
        "selection_split": "validation annotation groups only",
        "selected_metrics": selected_metrics,
        "test_samples": len(rows),
        "predicted_counts": {
            str(key): int(value)
            for key, value in sorted(predicted_counts.items())
        },
        "classes": class_rows,
    }
    (out_dir / "ensemble_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
