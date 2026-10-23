#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Predict cell probabilities and vote them inside every SAM mask."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.merge import merge
import torch

from train_field2_spatial_cnn import DualSourceCNN, mask_vote


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tile-data",
        default=r"workspace17_cnn\test_tiles",
    )
    parser.add_argument(
        "--model",
        default=r"workspace17_cnn\model\cnn_mask_vote.pt",
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace13_train_test\test_input",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace17_cnn\test_prediction",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def write_raster(path, array, profile, descriptions=None):
    with rasterio.open(path, "w", **profile) as destination:
        if array.ndim == 2:
            destination.write(array, 1)
        else:
            destination.write(array)
        if descriptions:
            for index, description in enumerate(descriptions, start=1):
                destination.set_band_description(index, description)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    prob_dir = out_dir / "cell_probability_tiles"
    map_dir = out_dir / "prediction_maps"
    class_dir = out_dir / "predicted_plots_by_class"
    prob_dir.mkdir(parents=True, exist_ok=True)
    map_dir.mkdir(parents=True, exist_ok=True)
    class_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        args.model,
        map_location="cpu",
        weights_only=False,
    )
    class_values = [int(value) for value in checkpoint["class_values"]]
    model = DualSourceCNN(len(class_values))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    tile_data_dir = Path(args.tile_data)
    summary = json.loads(
        (tile_data_dir / "summary.json").read_text(encoding="utf-8")
    )
    tile_names = summary["tiles"]
    sam_mean = checkpoint["sam_mean"][:, None, None]
    sam_scale = checkpoint["sam_scale"][:, None, None]
    hsi_mean = checkpoint["hsi_mean"][:, None, None]
    hsi_scale = checkpoint["hsi_scale"][:, None, None]

    probability_paths = []
    prediction_paths = []
    records = []
    for tile_name in tile_names:
        tile_payload = np.load(
            tile_data_dir / "tiles" / f"{tile_name}.npz"
        )
        sam = np.clip(
            (tile_payload["sam_map"].astype(np.float32) - sam_mean)
            / sam_scale,
            -8.0,
            8.0,
        )
        hsi = np.clip(
            (tile_payload["hsi_map"].astype(np.float32) - hsi_mean)
            / hsi_scale,
            -8.0,
            8.0,
        )
        with torch.no_grad():
            logits = model(
                torch.from_numpy(sam)[None].to(args.device),
                torch.from_numpy(hsi)[None].to(args.device),
            )
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        np.savez_compressed(
            prob_dir / f"{tile_name}_cell_probabilities.npz",
            probabilities=probabilities,
            class_values=np.asarray(class_values, dtype=np.int16),
        )

        with rasterio.open(
            Path(args.segmentation_dir)
            / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            profile = source.profile.copy()
            source_transform = source.transform
            crs = source.crs
            height = source.height
            width = source.width

        probability_profile = {
            "driver": "GTiff",
            "height": probabilities.shape[1],
            "width": probabilities.shape[2],
            "count": probabilities.shape[0],
            "dtype": "float32",
            "crs": crs,
            "transform": source_transform
            * Affine.scale(width / probabilities.shape[2], height / probabilities.shape[1]),
            "compress": "deflate",
            "predictor": 3,
            "BIGTIFF": "IF_SAFER",
        }
        probability_path = (
            prob_dir / f"{tile_name}_cell_probabilities.tif"
        )
        write_raster(
            probability_path,
            probabilities,
            probability_profile,
            [f"class_{value}" for value in class_values],
        )
        probability_paths.append(probability_path)

        prediction_map = np.zeros((height, width), dtype=np.int16)
        mask_ids = [
            int(value)
            for value in np.unique(segmentation)
            if value >= 0
        ]
        for mask_id in mask_ids:
            pooled = mask_vote(
                probabilities,
                segmentation,
                mask_id,
            )
            if pooled is None:
                continue
            predicted_category = int(
                class_values[int(pooled.argmax())]
            )
            mask = segmentation == mask_id
            prediction_map[mask] = predicted_category
            record = {
                "tile": tile_name,
                "mask_id": mask_id,
                "predicted_category": predicted_category,
                "confidence": float(pooled.max()),
            }
            for index, class_value in enumerate(class_values):
                record[f"probability_class_{class_value}"] = float(
                    pooled[index]
                )
            records.append(record)
        profile.update(
            driver="GTiff",
            dtype="int16",
            count=1,
            nodata=0,
            compress="deflate",
            predictor=2,
            BIGTIFF="IF_SAFER",
        )
        prediction_path = (
            map_dir / f"{tile_name}_predicted_classes.tif"
        )
        write_raster(prediction_path, prediction_map, profile)
        prediction_paths.append(prediction_path)
        print(
            f"{tile_name}: masks={len(mask_ids)}, "
            f"cell_shape={probabilities.shape[1:]}"
        )

    fieldnames = [
        "tile",
        "mask_id",
        "predicted_category",
        "confidence",
    ] + [
        f"probability_class_{class_value}"
        for class_value in class_values
    ]
    with (out_dir / "mask_vote_probabilities.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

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

    probability_datasets = [
        rasterio.open(path) for path in probability_paths
    ]
    try:
        probability_mosaic, probability_transform = merge(
            probability_datasets,
            nodata=np.nan,
            method="first",
        )
        probability_mosaic = probability_mosaic.astype(np.float32)
        probability_profile = probability_datasets[0].profile.copy()
        probability_profile.update(
            transform=probability_transform,
            height=probability_mosaic.shape[1],
            width=probability_mosaic.shape[2],
            driver="GTiff",
            dtype="float32",
            count=len(class_values),
            nodata=np.nan,
            compress="deflate",
            predictor=3,
            BIGTIFF="IF_SAFER",
        )
        write_raster(
            out_dir / "cell_probability_mosaic.tif",
            probability_mosaic,
            probability_profile,
            [f"class_{value}" for value in class_values],
        )
    finally:
        for dataset in probability_datasets:
            dataset.close()

    for class_value in class_values:
        binary = (mosaic == class_value).astype(np.uint8)
        binary_profile = profile.copy()
        binary_profile.update(dtype="uint8")
        write_raster(
            class_dir / f"class_{class_value:03d}.tif",
            binary,
            binary_profile,
        )
    details = {
        "model": str(Path(args.model).resolve()),
        "class_values": class_values,
        "tiles": tile_names,
        "masks": len(records),
        "outputs": {
            "cell_probability_mosaic": "cell_probability_mosaic.tif",
            "cell_probability_npz": "cell_probability_tiles/",
            "mask_vote_probabilities": "mask_vote_probabilities.csv",
            "predicted_class_mosaic": "predicted_class_mosaic.tif",
            "predicted_plots_by_class": "predicted_plots_by_class/",
        },
    }
    (out_dir / "prediction_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
