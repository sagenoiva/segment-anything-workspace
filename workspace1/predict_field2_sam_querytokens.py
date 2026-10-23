#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Predict all masks with the SLCA learnable-query-token classifier."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
import torch
from torch.utils.data import DataLoader, Dataset

from train_field2_mlp import Standardizer
from train_field2_sam_querytokens import (
    LAYER_NAMES,
    QueryTokenSLCA,
    collate_token_batch,
)


class TestTokenDataset(Dataset):
    def __init__(self, tokens, weights, indices, offsets, hsi):
        self.tokens = tokens
        self.weights = weights
        self.indices = indices
        self.offsets = offsets
        self.hsi = hsi

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        return {
            "tokens": torch.from_numpy(
                self.tokens[start:end].astype(np.float32)
            ),
            "weights": torch.from_numpy(self.weights[start:end]),
            "cell_indices": torch.from_numpy(self.indices[start:end]),
            "hsi": torch.from_numpy(self.hsi[index]),
            "label": 0,
            "soft_label": torch.zeros(1, dtype=torch.float32),
            "sample_index": index,
        }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=(
            r"workspace22_sam_querytokens"
            r"\test_features\query_token_features.npz"
        ),
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace13_train_test\test_input",
    )
    parser.add_argument(
        "--model",
        default=(
            r"workspace22_sam_querytokens"
            r"\model\query_token_slca.pt"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace22_sam_querytokens\test_prediction",
    )
    parser.add_argument("--batch-size", type=int, default=32)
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
    data = np.load(args.data)
    tokens = data["tokens"]
    cell_weights = data["cell_weights"]
    cell_indices = data["cell_indices"]
    offsets = data["offsets"]
    hsi_features = data["hsi_features"].astype(np.float32)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    tile_names = [str(value) for value in data["tile_names"].tolist()]

    checkpoint = torch.load(
        args.model,
        map_location="cpu",
        weights_only=False,
    )
    hsi_standardizer = Standardizer(
        checkpoint["hsi_standardizer_mean"],
        checkpoint["hsi_standardizer_scale"],
    )
    hsi_features = np.clip(
        hsi_standardizer.transform(hsi_features),
        -8.0,
        8.0,
    ).astype(np.float32)
    dataset = TestTokenDataset(
        tokens,
        cell_weights,
        cell_indices,
        offsets,
        hsi_features,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_token_batch,
    )
    model = QueryTokenSLCA(
        layer_count=checkpoint["layer_count"],
        token_dim=checkpoint["token_dim"],
        queries_per_layer=checkpoint["queries_per_layer"],
        global_queries=checkpoint["global_queries"],
        num_classes=checkpoint["num_classes"],
        hsi_mode=checkpoint["hsi_mode"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    probability_rows = []
    attention_rows = []
    sample_rows = []
    with torch.no_grad():
        for batch in loader:
            outputs = model(
                batch["tokens"].to(device),
                batch["mask"].to(device),
                batch["weights"].to(device),
                batch["hsi"].to(device),
            )
            probability_rows.append(
                torch.softmax(outputs["logits"], dim=1).cpu().numpy()
            )
            global_attention = outputs["global_attention"].view(
                len(batch["label"]),
                checkpoint["layer_count"],
                checkpoint["queries_per_layer"],
            )
            attention_rows.append(
                global_attention
                .sum(dim=2)
                .cpu()
                .numpy()
            )
            sample_rows.extend(batch["sample_index"].tolist())
    probabilities = np.concatenate(probability_rows)
    attention = np.concatenate(attention_rows)
    order = np.argsort(np.asarray(sample_rows))
    probabilities = probabilities[order]
    attention = attention[order]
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
                *[f"layer_attention_{name}" for name in LAYER_NAMES],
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
                    *[float(value) for value in attention[index]],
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
        prediction_map = np.zeros((height, width), dtype=np.int16)
        for index in indices:
            mask = segmentation == int(mask_ids[index])
            if not mask.any():
                raise ValueError(
                    f"{tile_name}: mask {int(mask_ids[index])} missing"
                )
            prediction_map[mask] = int(predicted_categories[index])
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
        for dataset_item in datasets:
            dataset_item.close()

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
        "mean_layer_attention": {
            name: float(value)
            for name, value in zip(
                LAYER_NAMES,
                attention.mean(axis=0),
            )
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
