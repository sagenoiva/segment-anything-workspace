#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Predict pointwise probabilities and vote inside each test SAM mask."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
import torch

from train_field2_sambox_point_mlp import PointThreeBranchMLP


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        default=r"workspace20_sambox\test_point_features.npz",
    )
    parser.add_argument(
        "--model",
        default=r"workspace20_sambox\model\mlp_sambox_point.pt",
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace13_train_test\test_input",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace20_sambox\test_prediction",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def write_raster(path, array, profile):
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array, 1)


def main():
    args = parse_args()
    data = np.load(args.features)
    checkpoint = torch.load(
        args.model,
        map_location="cpu",
        weights_only=False,
    )
    class_values = [int(value) for value in checkpoint["class_values"]]
    model = PointThreeBranchMLP(len(class_values))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    def standardized(values, mean, scale):
        return torch.from_numpy(
            np.clip(
                (values.astype(np.float32) - mean) / scale,
                -8.0,
                8.0,
            )
        ).to(args.device)

    token = standardized(
        data["point_token"],
        checkpoint["token_mean"],
        checkpoint["token_scale"],
    )
    feature_map = standardized(
        data["point_map"],
        checkpoint["feature_map_mean"],
        checkpoint["feature_map_scale"],
    )
    hsi = standardized(
        data["point_hsi"],
        checkpoint["hsi_mean"],
        checkpoint["hsi_scale"],
    )
    with torch.no_grad():
        point_probabilities = torch.cat(
            [
                torch.softmax(
                    model(
                        token[start : start + 4096],
                        feature_map[start : start + 4096],
                        hsi[start : start + 4096],
                    ),
                    dim=1,
                ).cpu()
                for start in range(0, len(token), 4096)
            ],
            dim=0,
        ).numpy()

    point_mask_index = data["point_mask_index"].astype(np.int64)
    point_weights = data["point_weights"].astype(np.float64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    tile_names = data["tile_names"].tolist()
    mask_probabilities = np.zeros(
        (len(mask_ids), len(class_values)),
        dtype=np.float64,
    )
    np.add.at(
        mask_probabilities,
        point_mask_index,
        point_probabilities * point_weights[:, None],
    )
    predicted_indices = mask_probabilities.argmax(axis=1)
    predicted_categories = np.asarray(
        [class_values[int(index)] for index in predicted_indices],
        dtype=np.int64,
    )
    out_dir = Path(args.out_dir)
    map_dir = out_dir / "prediction_maps"
    class_dir = out_dir / "predicted_plots_by_class"
    map_dir.mkdir(parents=True, exist_ok=True)
    class_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "point_probabilities.npz",
        point_probabilities=point_probabilities,
        point_mask_index=point_mask_index,
        mask_probabilities=mask_probabilities,
        mask_ids=mask_ids,
        tile_names=np.asarray(tile_names, dtype="U32"),
        class_values=np.asarray(class_values, dtype=np.int16),
    )
    with (out_dir / "mask_probabilities.csv").open(
        "w",
        encoding="utf-8",
    ) as handle:
        header = [
            "mask_index",
            "tile",
            "mask_id",
            "predicted_category",
            "confidence",
        ] + [
            f"probability_class_{value}"
            for value in class_values
        ]
        handle.write(",".join(header) + "\n")
        for index in range(len(mask_ids)):
            values = [
                index,
                tile_names[int(tile_indices[index])],
                int(mask_ids[index]),
                int(predicted_categories[index]),
                float(mask_probabilities[index].max()),
            ] + [
                float(value)
                for value in mask_probabilities[index]
            ]
            handle.write(
                ",".join(
                    str(value).replace(",", "")
                    for value in values
                )
                + "\n"
            )

    prediction_paths = []
    for tile_index, tile_name in enumerate(
        sorted(set(tile_names))
    ):
        with rasterio.open(
            Path(args.segmentation_dir)
            / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            profile = source.profile.copy()
        prediction_map = np.zeros(segmentation.shape, dtype=np.int16)
        indices = np.where(
            np.asarray(
                [name == tile_name for name in tile_names],
                dtype=bool,
            )
        )[0]
        for index in indices:
            prediction_map[
                segmentation == int(mask_ids[index])
            ] = predicted_categories[index]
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

    for class_value in class_values:
        binary = (mosaic == class_value).astype(np.uint8)
        class_profile = profile.copy()
        class_profile.update(dtype="uint8")
        write_raster(
            class_dir / f"class_{class_value:03d}.tif",
            binary,
            class_profile,
        )
    details = {
        "model": str(Path(args.model).resolve()),
        "masks": len(mask_ids),
        "points": len(point_probabilities),
        "class_values": class_values,
        "predicted_counts": {
            str(int(value)): int((predicted_categories == value).sum())
            for value in class_values
        },
        "outputs": {
            "point_probabilities": "point_probabilities.npz",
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
