#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Predict every unlabeled AMG mask without using ground-truth labels."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
import torch
from torch import nn

from train_field2_mlp import Standardizer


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


class BranchEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        dropout1,
        dropout2,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout1),
            nn.Linear(hidden_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout2),
        )

    def forward(self, features):
        return self.net(features)


class DualBranchMLP(nn.Module):
    def __init__(
        self,
        num_classes=11,
        sam_dim=512,
        hsi_dim=144,
    ):
        super().__init__()
        self.sam_dim = sam_dim
        self.hsi_dim = hsi_dim
        self.sam_branch = BranchEncoder(
            sam_dim,
            512,
            384,
            dropout1=0.50,
            dropout2=0.35,
        )
        self.hsi_branch = BranchEncoder(
            hsi_dim,
            256,
            192,
            dropout1=0.40,
            dropout2=0.30,
        )
        fused_dim = 384 + 192
        self.gate = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, num_classes),
        )

    def forward(self, features):
        sam = self.sam_branch(features[:, : self.sam_dim])
        hsi = self.hsi_branch(features[:, self.sam_dim :])
        fused = torch.cat([sam, hsi], dim=1)
        fused = fused * self.gate(fused)
        return self.head(fused)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature-dir",
        default=r"workspace11_field2p4\features",
    )
    parser.add_argument(
        "--amg-dir",
        default=r"workspace11_field2p4\amg",
    )
    parser.add_argument(
        "--model",
        default=(
            r"workspace10-final\hsi_sam_masks_80_20"
            r"\mlp_sam_hsi_80_20.pt"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace11_field2p4\prediction",
    )
    return parser.parse_args()


def write_raster(path, array, profile):
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array, 1)


def main():
    args = parse_args()
    feature_dir = Path(args.feature_dir)
    amg_dir = Path(args.amg_dir)
    out_dir = Path(args.out_dir)
    map_dir = out_dir / "prediction_maps"
    class_dir = out_dir / "predicted_plots_by_class"
    map_dir.mkdir(parents=True, exist_ok=True)
    class_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(feature_dir / "unlabeled_mask_features.npz")
    features = data["features"].astype(np.float32)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    feature_summary = json.loads(
        (feature_dir / "feature_summary.json").read_text(encoding="utf-8")
    )
    tile_names = feature_summary["tiles"]

    checkpoint = torch.load(
        args.model,
        map_location="cpu",
        weights_only=False,
    )
    if checkpoint.get("architecture") == "dual_branch_gated_mlp":
        model = DualBranchMLP(
            checkpoint["num_classes"],
            sam_dim=checkpoint.get("sam_dim", 512),
            hsi_dim=checkpoint.get(
                "hyperspectral_dim",
                checkpoint.get("hsi_dim", 144),
            ),
        )
    else:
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
    with torch.no_grad():
        logits = model(torch.from_numpy(standardizer.transform(features)))
        probabilities = torch.softmax(logits, dim=1).numpy()
    indices = probabilities.argmax(axis=1)
    model_classes = [int(value) for value in checkpoint["class_values"]]
    predicted_categories = np.asarray(
        [model_classes[int(index)] for index in indices],
        dtype=np.int64,
    )
    confidence = probabilities[np.arange(len(indices)), indices]

    rows = []
    for index in range(len(features)):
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
            amg_dir / f"{tile_name}_segmentation.tif"
        ) as source:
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
        path = map_dir / f"{tile_name}_predicted_classes.tif"
        write_raster(path, prediction_map, profile)
        prediction_paths.append(path)

    datasets = [rasterio.open(path) for path in prediction_paths]
    try:
        mosaic, mosaic_transform = merge(
            datasets,
            nodata=0,
            method="max",
        )
        mosaic = mosaic[0].astype(np.int16)
        profile = datasets[0].profile.copy()
        profile.update(
            transform=mosaic_transform,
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

    class_values = sorted(set(model_classes) | {11})
    predicted_counts = Counter(int(row["predicted_category"]) for row in rows)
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
        "model": str(Path(args.model).resolve()),
        "feature_dir": str(feature_dir.resolve()),
        "samples": len(rows),
        "ground_truth_used": False,
        "model_classes": model_classes,
        "predicted_counts": {
            str(key): int(value)
            for key, value in sorted(predicted_counts.items())
        },
        "predicted_mosaic": "predicted_class_mosaic.tif",
        "classes": class_rows,
    }
    (out_dir / "prediction_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
