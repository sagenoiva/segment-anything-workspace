#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Predict labeled AMG masks and export class GeoTIFFs with a trained MLP."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.merge import merge
from torch import nn

import torch

from train_field2_mlp import (
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)


class CombinedMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, num_classes),
        )

    def forward(self, features):
        return self.net(features)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=r"workspace11_field2p4\mask_dataset",
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace11_field2p4\amg",
    )
    parser.add_argument(
        "--model",
        default=(
            r"workspace10-final\hsi_sam_masks_80_20"
            r"\mlp_sam_hsi_80_20.pt"
        ),
    )
    parser.add_argument("--out-dir", default=None)
    return parser.parse_args()


def geometry_bounds(geometry):
    if not geometry:
        return None
    xs = []
    ys = []

    def visit(value):
        if isinstance(value, (list, tuple)):
            if len(value) == 2 and all(
                isinstance(item, (int, float)) for item in value
            ):
                xs.append(float(value[0]))
                ys.append(float(value[1]))
            else:
                for item in value:
                    visit(item)

    visit(geometry.get("coordinates", []))
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def bounds_intersect(first, second):
    return not (
        first[2] <= second[0]
        or first[0] >= second[2]
        or first[3] <= second[1]
        or first[1] >= second[3]
    )


def write_raster(path, array, profile):
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array, 1)


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    segmentation_dir = Path(args.segmentation_dir)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else data_root / "prediction"
    )
    map_dir = out_dir / "prediction_maps"
    class_dir = out_dir / "predicted_plots_by_class"
    map_dir.mkdir(parents=True, exist_ok=True)
    class_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(data_root / "mask_features.npz")
    features = data["features"].astype(np.float32)
    true_categories = data["labels"].astype(np.int64)
    annotation_ids = data["annotation_ids"].astype(np.int64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    summary = json.loads(
        (data_root / "dataset_summary.json").read_text(encoding="utf-8")
    )
    tile_names = summary["tiles"]

    checkpoint = torch.load(
        args.model,
        map_location="cpu",
        weights_only=False,
    )
    model = CombinedMLP(
        checkpoint["input_dim"],
        checkpoint["num_classes"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    standardizer = Standardizer(
        checkpoint["standardizer_mean"],
        checkpoint["standardizer_scale"],
    )
    x = standardizer.transform(features)
    with torch.no_grad():
        logits = model(torch.from_numpy(x))
        probabilities = torch.softmax(logits, dim=1).numpy()
    predicted_indices = probabilities.argmax(axis=1)
    model_class_values = [
        int(value) for value in checkpoint["class_values"]
    ]
    predicted_categories = np.asarray(
        [
            model_class_values[int(index)]
            for index in predicted_indices
        ],
        dtype=np.int64,
    )
    confidences = probabilities[
        np.arange(len(predicted_indices)),
        predicted_indices,
    ]

    prediction_rows = []
    for index in range(len(features)):
        prediction_rows.append(
            {
                "sample_index": index,
                "annotation_id": int(annotation_ids[index]),
                "mask_id": int(mask_ids[index]),
                "tile": tile_names[int(tile_indices[index])],
                "true_category": int(true_categories[index]),
                "predicted_category": int(predicted_categories[index]),
                "confidence": float(confidences[index]),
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
                "annotation_id",
                "mask_id",
                "tile",
                "true_category",
                "predicted_category",
                "confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    rows_by_tile = {}
    for row in prediction_rows:
        rows_by_tile.setdefault(row["tile"], []).append(row)
    prediction_paths = []
    for tile_name in sorted(rows_by_tile):
        segmentation_path = (
            segmentation_dir / f"{tile_name}_segmentation.tif"
        )
        with rasterio.open(segmentation_path) as source:
            segmentation = source.read(1)
            profile = source.profile.copy()
            height = source.height
            width = source.width
        prediction_map = np.zeros((height, width), dtype=np.int16)
        for row in rows_by_tile[tile_name]:
            mask = segmentation == row["mask_id"]
            if not mask.any():
                raise ValueError(
                    f"{tile_name}: mask {row['mask_id']} not found"
                )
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
        path = map_dir / f"{tile_name}_prediction.tif"
        write_raster(path, prediction_map, profile)
        prediction_paths.append(path)

    datasets = [rasterio.open(path) for path in prediction_paths]
    try:
        categorical_mosaic, mosaic_transform = merge(
            datasets,
            nodata=0,
            method="max",
        )
        categorical_mosaic = categorical_mosaic[0].astype(np.int16)
        profile = datasets[0].profile.copy()
        profile.update(
            transform=mosaic_transform,
            height=categorical_mosaic.shape[0],
            width=categorical_mosaic.shape[1],
            driver="GTiff",
            dtype="int16",
            count=1,
            nodata=0,
            compress="deflate",
            predictor=2,
            BIGTIFF="IF_SAFER",
        )
        write_raster(
            out_dir / "predicted_category_mosaic.tif",
            categorical_mosaic,
            profile,
        )

        class_values = sorted(
            set(model_class_values)
            | {
                int(row["true_category"])
                for row in prediction_rows
                if int(row["true_category"]) > 0
            }
        )
        predicted_mask_counts = Counter(
            int(row["predicted_category"]) for row in prediction_rows
        )
        class_rows = []
        for class_value in class_values:
            binary = (categorical_mosaic == class_value).astype(np.uint8)
            binary_profile = profile.copy()
            binary_profile.update(dtype="uint8")
            path = class_dir / f"class_{class_value:03d}.tif"
            write_raster(path, binary, binary_profile)
            class_rows.append(
                {
                    "category": int(class_value),
                    "predicted_masks": int(
                        predicted_mask_counts[class_value]
                    ),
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
    finally:
        for dataset in datasets:
            dataset.close()

    supported = np.isin(true_categories, model_class_values)
    class_to_index = {
        value: index for index, value in enumerate(model_class_values)
    }
    truth_indices = np.asarray(
        [class_to_index[int(value)] for value in true_categories[supported]],
        dtype=np.int64,
    )
    prediction_indices_supported = predicted_indices[supported]
    metrics = multiclass_metrics(
        truth_indices,
        prediction_indices_supported,
        model_class_values,
    )
    save_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        model_class_values,
        out_dir / "mask_confusion_matrix_supported_classes.png",
    )

    annotation_items = []
    for item in json.loads(
        (data_root / "annotations.geojson").read_text(encoding="utf-8")
    )["features"]:
        bounds = geometry_bounds(item.get("geometry"))
        if bounds is None:
            continue
        annotation_items.append(
            {
                "geometry": item["geometry"],
                "category": int(float(item["properties"]["category"])),
                "bounds": bounds,
            }
        )
    supported_set = set(model_class_values)
    pixel_truth_indices = []
    pixel_prediction_indices = []
    pixel_evaluated_pixels = 0
    for tile_name in sorted(rows_by_tile):
        with rasterio.open(
            map_dir / f"{tile_name}_prediction.tif"
        ) as source:
            prediction_map = source.read(1)
            transform = source.transform
            bounds = tuple(source.bounds)
            height = source.height
            width = source.width
        overlapping = [
            item
            for item in annotation_items
            if bounds_intersect(item["bounds"], bounds)
        ]
        ground_truth = rasterize(
            [
                (item["geometry"], item["category"])
                for item in overlapping
            ],
            out_shape=(height, width),
            transform=transform,
            fill=0,
            all_touched=False,
            dtype=np.int16,
        )
        valid = (
            (ground_truth > 0)
            & (prediction_map > 0)
            & np.isin(ground_truth, model_class_values)
        )
        truth = ground_truth[valid]
        predicted = prediction_map[valid]
        pixel_evaluated_pixels += int(truth.size)
        pixel_truth_indices.extend(
            class_to_index[int(value)] for value in truth.tolist()
        )
        pixel_prediction_indices.extend(
            class_to_index[int(value)] for value in predicted.tolist()
        )
    pixel_metrics = multiclass_metrics(
        np.asarray(pixel_truth_indices, dtype=np.int64),
        np.asarray(pixel_prediction_indices, dtype=np.int64),
        model_class_values,
    )
    save_confusion_matrix(
        np.asarray(pixel_metrics["confusion_matrix"]),
        model_class_values,
        out_dir / "pixel_confusion_matrix_supported_classes.png",
    )
    with (out_dir / "pixel_accuracy_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "pixel_accuracy",
                "pixel_balanced_accuracy",
                "pixel_macro_f1",
                "evaluated_pixels",
            ]
        )
        writer.writerow(
            [
                pixel_metrics["accuracy"],
                pixel_metrics["balanced_accuracy"],
                pixel_metrics["macro_f1"],
                pixel_evaluated_pixels,
            ]
        )
    with (out_dir / "pixel_per_class_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "category",
                "precision",
                "recall",
                "f1",
                "support_pixels",
            ]
        )
        for class_value in model_class_values:
            item = pixel_metrics["per_class"][str(int(class_value))]
            writer.writerow(
                [
                    int(class_value),
                    item["precision"],
                    item["recall"],
                    item["f1"],
                    item["support"],
                ]
            )
    details = {
        "model": str(Path(args.model).resolve()),
        "data_root": str(data_root.resolve()),
        "segmentation_dir": str(segmentation_dir.resolve()),
        "samples": len(prediction_rows),
        "tiles": sorted(rows_by_tile),
        "model_class_values": model_class_values,
        "true_category_counts": {
            str(key): int(value)
            for key, value in sorted(
                Counter(int(row["true_category"]) for row in prediction_rows).items()
            )
        },
        "predicted_category_counts": {
            str(key): int(value)
            for key, value in sorted(predicted_mask_counts.items())
        },
        "supported_truth_samples": int(supported.sum()),
        "unsupported_truth_samples": int((~supported).sum()),
        "mask_metrics_on_supported_classes": metrics,
        "pixel_metrics_on_supported_classes": pixel_metrics,
        "evaluated_labeled_pixels": int(pixel_evaluated_pixels),
        "class_tifs": class_rows,
    }
    (out_dir / "prediction_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
