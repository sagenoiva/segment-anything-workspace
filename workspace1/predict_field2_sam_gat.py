#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Predict all p4 masks with the sparse GAT model."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
import torch

from train_field2_mlp import Standardizer
from train_field2_sam_gat import SparseGATClassifier


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--graph",
        default=r"workspace27_sam_gat\graphs\test_graph.npz",
    )
    parser.add_argument(
        "--model",
        default=r"workspace27_sam_gat\model\gat_model.pt",
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace13_train_test\test_input",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace27_sam_gat\test_prediction",
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def write_raster(path, array, profile):
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array, 1)


def main():
    args = parse_args()
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    graph = np.load(args.graph)
    embeddings = graph["embeddings"].astype(np.float32)
    edge_index = graph["edge_index"].astype(np.int64)
    edge_weight = graph["edge_weight"].astype(np.float32)
    mask_ids = graph["mask_ids"].astype(np.int64)
    tile_indices = graph["tile_indices"].astype(np.int64)
    tile_names = [
        str(value) for value in graph["tile_names"].tolist()
    ]
    checkpoint = torch.load(
        args.model,
        map_location="cpu",
        weights_only=False,
    )
    standardizer = Standardizer(
        checkpoint["standardizer_mean"],
        checkpoint["standardizer_scale"],
    )
    features = np.clip(
        standardizer.transform(embeddings),
        -8.0,
        8.0,
    ).astype(np.float32)
    model = SparseGATClassifier(
        input_dim=checkpoint["input_dim"],
        num_classes=checkpoint["num_classes"],
        hidden_dim=checkpoint["hidden_dim"],
        heads=checkpoint["heads"],
        dropout=0.30,
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(features).to(device),
            torch.from_numpy(edge_index).to(device),
            torch.from_numpy(edge_weight).to(device),
        )
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    predicted_indices = probabilities.argmax(axis=1)
    class_values = [
        int(value) for value in checkpoint["class_values"]
    ]
    predicted_categories = np.asarray(
        [class_values[int(index)] for index in predicted_indices],
        dtype=np.int64,
    )
    confidence = probabilities[
        np.arange(len(predicted_indices)),
        predicted_indices,
    ]
    out_dir = Path(args.out_dir)
    map_dir = out_dir / "prediction_maps"
    class_dir = out_dir / "predicted_plots_by_class"
    map_dir.mkdir(parents=True, exist_ok=True)
    class_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "mask_probabilities.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "tile",
                "mask_id",
                "predicted_category",
                "confidence",
                *[f"prob_{value}" for value in class_values],
            ]
        )
        for index in range(len(mask_ids)):
            writer.writerow(
                [
                    index,
                    tile_names[int(tile_indices[index])],
                    int(mask_ids[index]),
                    int(predicted_categories[index]),
                    float(confidence[index]),
                    *[float(value) for value in probabilities[index]],
                ]
            )
    rows_by_tile = {}
    for index in range(len(mask_ids)):
        rows_by_tile.setdefault(int(tile_indices[index]), []).append(index)
    prediction_paths = []
    for tile_index, indices in sorted(rows_by_tile.items()):
        tile_name = tile_names[tile_index]
        with rasterio.open(
            Path(args.segmentation_dir)
            / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            profile = source.profile.copy()
            height = source.height
            width = source.width
        prediction = np.zeros((height, width), dtype=np.int16)
        for index in indices:
            mask = segmentation == int(mask_ids[index])
            if not mask.any():
                raise ValueError(
                    f"{tile_name}: missing mask {int(mask_ids[index])}"
                )
            prediction[mask] = int(predicted_categories[index])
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
        write_raster(path, prediction, profile)
        prediction_paths.append(path)
    datasets = [rasterio.open(path) for path in prediction_paths]
    try:
        mosaic, mosaic_transform = merge(datasets, nodata=0, method="max")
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
    counts = Counter(int(value) for value in predicted_categories)
    class_rows = []
    for class_value in class_values:
        binary = (mosaic == class_value).astype(np.uint8)
        binary_profile = profile.copy()
        binary_profile.update(dtype="uint8")
        path = class_dir / f"class_{class_value:03d}.tif"
        write_raster(path, binary, binary_profile)
        class_rows.append(
            {
                "category": class_value,
                "predicted_masks": int(counts[class_value]),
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
        "masks": int(len(mask_ids)),
        "predicted_counts": {
            str(value): int(counts[value]) for value in class_values
        },
        "outputs": {
            "mask_probabilities": "mask_probabilities.csv",
            "predicted_class_mosaic": "predicted_class_mosaic.tif",
            "prediction_maps": "prediction_maps/",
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
