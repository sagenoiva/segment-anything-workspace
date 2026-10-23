#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Combine predicted classes with manual labels into one thematic raster."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prediction-dir",
        default=(
            r"workspace23_all_labels_90_10"
            r"\thematic\prediction\prediction_maps"
        ),
    )
    parser.add_argument(
        "--manual-dir",
        default=(
            r"workspace23_all_labels_90_10"
            r"\train_dataset\labeled_segmentation"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace23_all_labels_90_10\thematic",
    )
    return parser.parse_args()


def write_raster(path, array, profile):
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array, 1)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prediction_paths = sorted(
        Path(args.prediction_dir).glob("*_predicted_classes.tif")
    )
    tile_names = [
        path.name[: -len("_predicted_classes.tif")]
        for path in prediction_paths
    ]
    manual_paths = [
        Path(args.manual_dir) / f"{tile_name}_labeled_classes.tif"
        for tile_name in tile_names
    ]
    missing = [str(path) for path in manual_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(missing)

    prediction_sets = [rasterio.open(path) for path in prediction_paths]
    manual_sets = [rasterio.open(path) for path in manual_paths]
    try:
        prediction_mosaic, prediction_transform = merge(
            prediction_sets,
            nodata=0,
            method="max",
        )
        manual_mosaic, manual_transform = merge(
            manual_sets,
            nodata=0,
            method="max",
        )
        prediction = prediction_mosaic[0].astype(np.int16)
        manual = manual_mosaic[0].astype(np.int16)
        if not prediction_transform.almost_equals(manual_transform):
            raise ValueError("prediction/manual transform mismatch")
        if prediction.shape != manual.shape:
            raise ValueError(
                f"prediction/manual shape mismatch: "
                f"{prediction.shape} vs {manual.shape}"
            )
        profile = prediction_sets[0].profile.copy()
        profile.update(
            transform=prediction_transform,
            height=prediction.shape[0],
            width=prediction.shape[1],
            driver="GTiff",
            dtype="int16",
            count=1,
            nodata=0,
            compress="deflate",
            predictor=2,
            BIGTIFF="IF_SAFER",
        )
        write_raster(
            out_dir / "manual_class_mosaic.tif",
            manual,
            profile,
        )
        write_raster(
            out_dir / "prediction_all_masks.tif",
            prediction,
            profile,
        )
        thematic = prediction.copy()
        thematic[manual > 0] = manual[manual > 0]
        write_raster(
            out_dir / "thematic_manual_plus_prediction.tif",
            thematic,
            profile,
        )
        prediction_only = prediction.copy()
        prediction_only[manual > 0] = 0
        write_raster(
            out_dir / "prediction_outside_manual.tif",
            prediction_only,
            profile,
        )
        manual_mask_profile = profile.copy()
        manual_mask_profile.update(dtype="uint8")
        write_raster(
            out_dir / "manual_mask.tif",
            (manual > 0).astype(np.uint8),
            manual_mask_profile,
        )
        details = {
            "tiles": tile_names,
            "shape": list(prediction.shape),
            "manual_pixels": int((manual > 0).sum()),
            "prediction_pixels_all": int((prediction > 0).sum()),
            "prediction_pixels_outside_manual": int(
                (prediction_only > 0).sum()
            ),
            "manual_class_pixels": {
                str(value): int(count)
                for value, count in sorted(
                    Counter(manual[manual > 0].tolist()).items()
                )
            },
            "predicted_class_pixels": {
                str(value): int(count)
                for value, count in sorted(
                    Counter(prediction[prediction > 0].tolist()).items()
                )
            },
        }
        (out_dir / "thematic_details.json").write_text(
            json.dumps(details, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(details, ensure_ascii=False, indent=2))
    finally:
        for dataset in prediction_sets + manual_sets:
            dataset.close()


if __name__ == "__main__":
    main()
