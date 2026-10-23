#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Select a validation-only model blend and predict p4 test masks."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
import torch

from train_field2_amg_hsi_improved import grouped_stratified_split
from train_field2_dual_branch import DualBranchMLP
from train_field2_mlp import Standardizer, multiclass_metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-data",
        default=(
            r"workspace13_train_test"
            r"\train_dataset\mask_features.npz"
        ),
    )
    parser.add_argument(
        "--test-feature-dir",
        default=r"workspace13_train_test\test_features",
    )
    parser.add_argument(
        "--test-amg-dir",
        default=r"workspace13_train_test\test_input",
    )
    parser.add_argument(
        "--hard-model",
        default=(
            r"workspace13_train_test\improved_capacity\model"
            r"\mlp_sam_hsi_dual_branch.pt"
        ),
    )
    parser.add_argument(
        "--soft-model",
        default=(
            r"workspace13_train_test\improved_soft_model\model"
            r"\mlp_sam_hsi_soft_dual_branch.pt"
        ),
    )
    parser.add_argument(
        "--mixup-model",
        default=(
            r"workspace13_train_test\improved_soft_mixup\model"
            r"\mlp_sam_hsi_soft_dual_branch.pt"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace13_train_test\improved_ensemble",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_model(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )
    model = DualBranchMLP(
        checkpoint["num_classes"],
        sam_dim=checkpoint.get("sam_dim", 512),
        hsi_dim=checkpoint.get(
            "hyperspectral_dim",
            checkpoint.get("hsi_dim", 144),
        ),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    standardizer = Standardizer(
        checkpoint["standardizer_mean"],
        checkpoint["standardizer_scale"],
    )
    return model, standardizer, checkpoint


def predict_probabilities(model, standardizer, features):
    standardized = np.clip(
        standardizer.transform(features),
        -8.0,
        8.0,
    )
    with torch.no_grad():
        logits = model(torch.from_numpy(standardized))
        return torch.softmax(logits, dim=1).numpy()


def write_raster(path, array, profile):
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array, 1)


def main():
    args = parse_args()
    train_data = np.load(args.train_data)
    features = train_data["features"].astype(np.float32)
    categories = train_data["labels"].astype(np.int64)
    groups = train_data["group_ids"].astype(np.int64)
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

    hard_model, hard_standardizer, hard_checkpoint = load_model(
        args.hard_model
    )
    soft_model, soft_standardizer, soft_checkpoint = load_model(
        args.soft_model
    )
    mixup_model, mixup_standardizer, mixup_checkpoint = load_model(
        args.mixup_model
    )
    if hard_checkpoint["class_values"] != soft_checkpoint["class_values"]:
        raise ValueError("model class vocabularies differ")
    if hard_checkpoint["class_values"] != mixup_checkpoint["class_values"]:
        raise ValueError("model class vocabularies differ")
    model_class_values = [
        int(value) for value in hard_checkpoint["class_values"]
    ]
    if model_class_values != class_values:
        raise ValueError("training/model class vocabularies differ")

    hard_validation = predict_probabilities(
        hard_model,
        hard_standardizer,
        features[validation_indices],
    )
    soft_validation = predict_probabilities(
        soft_model,
        soft_standardizer,
        features[validation_indices],
    )
    mixup_validation = predict_probabilities(
        mixup_model,
        mixup_standardizer,
        features[validation_indices],
    )
    search = []
    best = None
    for hard_steps in range(11):
        for soft_steps in range(11 - hard_steps):
            mixup_steps = 10 - hard_steps - soft_steps
            weights = np.asarray(
                [hard_steps, soft_steps, mixup_steps],
                dtype=np.float64,
            ) / 10.0
            combined = (
                weights[0] * hard_validation
                + weights[1] * soft_validation
                + weights[2] * mixup_validation
            )
            metrics = multiclass_metrics(
                labels[validation_indices],
                combined.argmax(axis=1),
                class_values,
            )
            row = {
                "hard_weight": float(weights[0]),
                "soft_weight": float(weights[1]),
                "mixup_weight": float(weights[2]),
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
            search.append(row)
            score = (metrics["macro_f1"], metrics["balanced_accuracy"])
            if best is None or score > best[0]:
                best = (score, row)
    selected = best[1]
    hard_weight = selected["hard_weight"]
    soft_weight = selected["soft_weight"]
    mixup_weight = selected["mixup_weight"]
    print(
        f"selected hard_weight={hard_weight:.2f}, "
        f"soft_weight={soft_weight:.2f}, "
        f"mixup_weight={mixup_weight:.2f}, "
        f"validation_macro_f1={selected['macro_f1']:.4f}"
    )

    out_dir = Path(args.out_dir)
    map_dir = out_dir / "prediction_maps"
    class_dir = out_dir / "predicted_plots_by_class"
    map_dir.mkdir(parents=True, exist_ok=True)
    class_dir.mkdir(parents=True, exist_ok=True)
    test_data = np.load(
        Path(args.test_feature_dir) / "unlabeled_mask_features.npz"
    )
    test_features = test_data["features"].astype(np.float32)
    mask_ids = test_data["mask_ids"].astype(np.int64)
    tile_indices = test_data["tile_indices"].astype(np.int64)
    feature_summary = json.loads(
        (
            Path(args.test_feature_dir) / "feature_summary.json"
        ).read_text(encoding="utf-8")
    )
    tile_names = feature_summary["tiles"]
    hard_test = predict_probabilities(
        hard_model,
        hard_standardizer,
        test_features,
    )
    soft_test = predict_probabilities(
        soft_model,
        soft_standardizer,
        test_features,
    )
    mixup_test = predict_probabilities(
        mixup_model,
        mixup_standardizer,
        test_features,
    )
    probabilities = (
        hard_weight * hard_test
        + soft_weight * soft_test
        + mixup_weight * mixup_test
    )
    predicted_indices = probabilities.argmax(axis=1)
    predicted_categories = np.asarray(
        [
            model_class_values[int(index)]
            for index in predicted_indices
        ],
        dtype=np.int64,
    )
    confidence = probabilities[
        np.arange(len(predicted_indices)),
        predicted_indices,
    ]
    rows = []
    for index in range(len(test_features)):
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
            Path(args.test_amg_dir)
            / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            profile = source.profile.copy()
            height = source.height
            width = source.width
        prediction_map = np.zeros((height, width), dtype=np.int16)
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
    for class_value in model_class_values:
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
        "hard_model": str(Path(args.hard_model).resolve()),
        "soft_model": str(Path(args.soft_model).resolve()),
        "mixup_model": str(Path(args.mixup_model).resolve()),
        "selection_split": "validation annotation groups only",
        "selected_weights": {
            "hard": hard_weight,
            "soft": soft_weight,
            "mixup": mixup_weight,
        },
        "selected_validation_metrics": {
            "accuracy": selected["accuracy"],
            "balanced_accuracy": selected["balanced_accuracy"],
            "macro_f1": selected["macro_f1"],
        },
        "weight_search": search,
        "test_samples": len(rows),
        "predicted_counts": {
            str(key): int(value)
            for key, value in sorted(predicted_counts.items())
        },
        "class_tifs": class_rows,
    }
    (out_dir / "ensemble_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
