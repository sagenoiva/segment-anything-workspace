#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Apply the HSI-only 1/3 specialist to eligible base predictions."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
import torch

from train_field2_hsi_13_specialist import HSI13Classifier
from train_field2_mlp import Standardizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-predictions",
        default=(
            r"workspace21_sam_multilevel"
            r"\test_prediction_no_mixup\mask_probabilities.csv"
        ),
    )
    parser.add_argument(
        "--test-features",
        default=(
            r"workspace21_sam_multilevel"
            r"\test_features\multilevel_features.npz"
        ),
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace13_train_test\test_input",
    )
    parser.add_argument(
        "--model",
        default=(
            r"workspace24_hsi_13_refine"
            r"\model\hsi_13_specialist.pt"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace24_hsi_13_refine\test_prediction",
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
    checkpoint = torch.load(
        args.model,
        map_location="cpu",
        weights_only=False,
    )
    model = HSI13Classifier().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    standardizer = Standardizer(
        checkpoint["standardizer_mean"],
        checkpoint["standardizer_scale"],
    )
    threshold = float(checkpoint["selected_threshold"])

    base_rows = list(
        csv.DictReader(
            Path(args.base_predictions).open(
                encoding="utf-8",
                newline="",
            )
        )
    )
    feature_data = np.load(args.test_features)
    feature_tile_names = [
        str(value)
        for value in feature_data["tile_names"].tolist()
    ]
    feature_mask_ids = feature_data["mask_ids"].astype(np.int64)
    feature_tile_indices = feature_data["tile_indices"].astype(np.int64)
    feature_matrix = feature_data["features"].astype(np.float32)
    hsi_by_key = {
        (
            feature_tile_names[int(tile_index)],
            int(mask_id),
        ): feature_matrix[index, -144:]
        for index, (mask_id, tile_index) in enumerate(
            zip(feature_mask_ids.tolist(), feature_tile_indices.tolist())
        )
    }

    eligible_positions = []
    hsi_rows = []
    base_categories = []
    for position, row in enumerate(base_rows):
        base_category = int(row["predicted_category"])
        base_categories.append(base_category)
        if base_category not in (1, 3):
            continue
        key = (row["tile"], int(row["mask_id"]))
        if key not in hsi_by_key:
            raise ValueError(f"missing HSI features for {key}")
        eligible_positions.append(position)
        hsi_rows.append(hsi_by_key[key])
    base_categories = np.asarray(base_categories, dtype=np.int64)
    refined_categories = base_categories.copy()
    specialist_categories = np.full(
        len(base_rows),
        -1,
        dtype=np.int64,
    )
    specialist_confidence = np.zeros(
        len(base_rows),
        dtype=np.float32,
    )
    if eligible_positions:
        hsi = np.stack(hsi_rows).astype(np.float32)
        hsi = np.clip(
            standardizer.transform(hsi),
            -8.0,
            8.0,
        ).astype(np.float32)
        probabilities = []
        with torch.no_grad():
            for start in range(0, len(hsi), 512):
                logits = model(
                    torch.from_numpy(hsi[start : start + 512]).to(device)
                )
                probabilities.append(
                    torch.softmax(logits, dim=1).cpu().numpy()
                )
        probabilities = np.concatenate(probabilities)
        specialist_indices = probabilities.argmax(axis=1)
        eligible_categories = np.where(
            specialist_indices == 0,
            1,
            3,
        )
        eligible_confidence = probabilities.max(axis=1)
        for local_index, position in enumerate(eligible_positions):
            specialist_categories[position] = eligible_categories[local_index]
            specialist_confidence[position] = eligible_confidence[local_index]
            if (
                eligible_categories[local_index] != base_categories[position]
                and eligible_confidence[local_index] >= threshold
            ):
                refined_categories[position] = eligible_categories[local_index]

    out_dir = Path(args.out_dir)
    map_dir = out_dir / "prediction_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "refined_predictions.csv").open(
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
                "base_category",
                "specialist_category",
                "specialist_confidence",
                "refined_category",
                "changed",
            ]
        )
        for index, row in enumerate(base_rows):
            writer.writerow(
                [
                    index,
                    row["tile"],
                    int(row["mask_id"]),
                    int(base_categories[index]),
                    int(specialist_categories[index]),
                    float(specialist_confidence[index]),
                    int(refined_categories[index]),
                    int(base_categories[index] != refined_categories[index]),
                ]
            )

    rows_by_tile = {}
    for index, row in enumerate(base_rows):
        rows_by_tile.setdefault(row["tile"], []).append(index)
    prediction_paths = []
    for tile_name, indices in sorted(rows_by_tile.items()):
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
            mask_id = int(base_rows[index]["mask_id"])
            mask = segmentation == mask_id
            if not mask.any():
                raise ValueError(f"{tile_name}: missing mask {mask_id}")
            prediction[mask] = int(refined_categories[index])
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

    counts = Counter(int(value) for value in refined_categories)
    changed = base_categories != refined_categories
    details = {
        "model": str(Path(args.model).resolve()),
        "threshold": threshold,
        "masks": int(len(base_rows)),
        "eligible_masks": int(len(eligible_positions)),
        "changed_masks": int(changed.sum()),
        "base_counts": {
            str(value): int(count)
            for value, count in sorted(Counter(base_categories.tolist()).items())
        },
        "refined_counts": {
            str(value): int(count)
            for value, count in sorted(counts.items())
        },
        "output": "predicted_class_mosaic.tif",
    }
    (out_dir / "refinement_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
