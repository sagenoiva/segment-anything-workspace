#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Use GAT only for spatially supported masks and fall back to base SLCA."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
import torch

from train_field2_mlp import multiclass_metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-features",
        default=r"workspace15_final\train_dataset\mask_features.npz",
    )
    parser.add_argument(
        "--split",
        default=(
            r"workspace21_sam_multilevel"
            r"\model_no_mixup\split_assignments.csv"
        ),
    )
    parser.add_argument(
        "--summary",
        default=r"workspace15_final\train_dataset\dataset_summary.json",
    )
    parser.add_argument(
        "--base-validation",
        default=(
            r"workspace21_sam_multilevel"
            r"\model_no_mixup\predictions.csv"
        ),
    )
    parser.add_argument(
        "--gat-validation",
        default=r"workspace27_sam_gat\model\predictions.csv",
    )
    parser.add_argument(
        "--base-test",
        default=(
            r"workspace21_sam_multilevel"
            r"\test_prediction_no_mixup\mask_probabilities.csv"
        ),
    )
    parser.add_argument(
        "--gat-test",
        default=(
            r"workspace27_sam_gat"
            r"\test_prediction\mask_probabilities.csv"
        ),
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace13_train_test\test_input",
    )
    parser.add_argument(
        "--hyperspectral-pixel-area",
        type=float,
        default=2040.8641904418705,
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace27_sam_gat\hybrid",
    )
    return parser.parse_args()


def write_raster(path, array, profile):
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array, 1)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_data = np.load(args.train_features)
    tile_names = json.loads(
        Path(args.summary).read_text(encoding="utf-8")
    )["tiles"]
    mask_areas = train_data["mask_areas"].astype(np.float64)
    labels_raw = train_data["labels"].astype(np.int64)
    tile_indices = train_data["tile_indices"].astype(np.int64)
    tile_areas = {}
    tile_dir = Path("output/band4_10m")
    for tile_index in np.unique(tile_indices).tolist():
        tile_name = tile_names[int(tile_index)]
        with rasterio.open(tile_dir / f"{tile_name}.tif") as source:
            tile_areas[int(tile_index)] = abs(
                source.transform.a * source.transform.e
            )
    equivalent_area = np.asarray(
        [
            mask_areas[index]
            * tile_areas[int(tile_indices[index])]
            / args.hyperspectral_pixel_area
            for index in range(len(mask_areas))
        ],
        dtype=np.float64,
    )
    split_frame = pd.read_csv(args.split)
    validation_indices = split_frame[
        split_frame["split"] == "validation"
    ]["sample_index"].to_numpy()
    base_validation = {
        int(row["sample_index"]): int(row["predicted_category"])
        for row in csv.DictReader(open(args.base_validation, encoding="utf-8"))
    }
    gat_validation = {
        int(row["sample_index"]): int(
            row.get("predicted_category", row.get("graph_category"))
        )
        for row in csv.DictReader(open(args.gat_validation, encoding="utf-8"))
    }
    true_categories = labels_raw[validation_indices]
    base_categories = np.asarray(
        [base_validation[int(index)] for index in validation_indices],
        dtype=np.int64,
    )
    gat_categories = np.asarray(
        [gat_validation[int(index)] for index in validation_indices],
        dtype=np.int64,
    )
    area_validation = equivalent_area[validation_indices]
    class_values = sorted(np.unique(true_categories).tolist())
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in true_categories],
        dtype=np.int64,
    )
    thresholds = [
        0.0,
        0.5,
        1.0,
        2.0,
        3.0,
        4.0,
        6.0,
        8.0,
        10.0,
        15.0,
        float("inf"),
    ]
    rows = []
    best = None
    for threshold in thresholds:
        categories = np.where(
            area_validation < threshold,
            base_categories,
            gat_categories,
        )
        predictions = np.asarray(
            [class_to_index[int(value)] for value in categories],
            dtype=np.int64,
        )
        metrics = multiclass_metrics(labels, predictions, class_values)
        row = {
            "small_area_threshold_hsi_pixels": (
                "inf" if np.isinf(threshold) else threshold
            ),
            "small_masks": int((area_validation < threshold).sum()),
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
        }
        rows.append(row)
        score = (row["macro_f1"], row["balanced_accuracy"])
        if best is None or score > best[0]:
            best = (score, row)
    selected = best[1]
    selected_threshold = (
        float("inf")
        if selected["small_area_threshold_hsi_pixels"] == "inf"
        else float(selected["small_area_threshold_hsi_pixels"])
    )
    pd.DataFrame(rows).to_csv(
        out_dir / "validation_threshold_search.csv",
        index=False,
    )

    base_test = pd.read_csv(args.base_test)
    gat_test = pd.read_csv(args.gat_test)
    base_index = {
        (row.tile, int(row.mask_id)): int(row.predicted_category)
        for row in base_test.itertuples()
    }
    gat_index = {
        (row.tile, int(row.mask_id)): int(row.predicted_category)
        for row in gat_test.itertuples()
    }
    keys = list(base_index)
    if set(keys) != set(gat_index):
        raise ValueError("base/GAT test masks differ")
    rows_by_tile = {}
    for key in keys:
        rows_by_tile.setdefault(key[0], []).append(key)
    map_dir = out_dir / "prediction_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    hybrid_paths = []
    large_gat_paths = []
    area_by_key = {}
    for tile_name, tile_keys in sorted(rows_by_tile.items()):
        with rasterio.open(
            Path(args.segmentation_dir)
            / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            profile = source.profile.copy()
            tile_pixel_area = abs(
                source.transform.a * source.transform.e
            )
        counts = np.bincount(
            segmentation[segmentation >= 0],
        )
        hybrid = np.zeros(segmentation.shape, dtype=np.int16)
        large_gat = np.zeros(segmentation.shape, dtype=np.int16)
        for key in tile_keys:
            mask_id = key[1]
            mask = segmentation == mask_id
            if not mask.any():
                raise ValueError(f"{tile_name}: missing mask {mask_id}")
            equivalent = (
                counts[mask_id]
                * tile_pixel_area
                / args.hyperspectral_pixel_area
            )
            area_by_key[key] = float(equivalent)
            base_category = base_index[key]
            gat_category = gat_index[key]
            if equivalent < selected_threshold:
                hybrid[mask] = base_category
            else:
                hybrid[mask] = gat_category
                large_gat[mask] = gat_category
        profile.update(
            driver="GTiff",
            dtype="int16",
            count=1,
            nodata=0,
            compress="deflate",
            predictor=2,
            BIGTIFF="IF_SAFER",
        )
        hybrid_path = map_dir / f"{tile_name}_hybrid.tif"
        gat_path = map_dir / f"{tile_name}_gat_large_only.tif"
        write_raster(hybrid_path, hybrid, profile)
        write_raster(gat_path, large_gat, profile)
        hybrid_paths.append(hybrid_path)
        large_gat_paths.append(gat_path)

    def merge_and_write(paths, path):
        datasets = [rasterio.open(item) for item in paths]
        try:
            mosaic, transform = merge(datasets, nodata=0, method="max")
            mosaic = mosaic[0].astype(np.int16)
            profile = datasets[0].profile.copy()
            profile.update(
                transform=transform,
                height=mosaic.shape[0],
                width=mosaic.shape[1],
            )
            write_raster(path, mosaic, profile)
        finally:
            for dataset in datasets:
                dataset.close()

    merge_and_write(
        hybrid_paths,
        out_dir / "hybrid_mosaic.tif",
    )
    merge_and_write(
        large_gat_paths,
        out_dir / "gat_large_only_mosaic.tif",
    )
    with (out_dir / "hybrid_predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "tile",
                "mask_id",
                "equivalent_hsi_pixels",
                "base_category",
                "gat_category",
                "use_gat",
            ]
        )
        for key in keys:
            use_gat = area_by_key[key] >= selected_threshold
            writer.writerow(
                [
                    key[0],
                    key[1],
                    area_by_key[key],
                    base_index[key],
                    gat_index[key],
                    int(use_gat),
                ]
            )
    details = {
        "selected_small_area_threshold_hsi_pixels": (
            "inf" if np.isinf(selected_threshold) else selected_threshold
        ),
        "selected_validation": selected,
        "validation_threshold_search": rows,
        "p4_total_masks": len(keys),
        "p4_gat_masks": int(
            sum(
                area_by_key[key] >= selected_threshold
                for key in keys
            )
        ),
        "outputs": {
            "hybrid_mosaic": "hybrid_mosaic.tif",
            "gat_large_only_mosaic": "gat_large_only_mosaic.tif",
            "hybrid_predictions": "hybrid_predictions.csv",
        },
    }
    (out_dir / "hybrid_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
