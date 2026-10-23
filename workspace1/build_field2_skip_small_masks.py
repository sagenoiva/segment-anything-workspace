#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a base-SLCA prediction with undersized masks left as nodata."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        default=(
            r"workspace21_sam_multilevel"
            r"\test_prediction_no_mixup\mask_probabilities.csv"
        ),
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace13_train_test\test_input",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace28_slca_skip_small\test_prediction",
    )
    parser.add_argument("--min-area-m2", type=float, default=2040.8641904418705)
    return parser.parse_args()


def write_raster(path, array, profile):
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array, 1)


def main():
    args = parse_args()
    rows = list(
        csv.DictReader(
            Path(args.predictions).open(
                encoding="utf-8",
                newline="",
            )
        )
    )
    rows_by_tile = defaultdict(list)
    for row in rows:
        rows_by_tile[row["tile"]].append(row)
    out_dir = Path(args.out_dir)
    map_dir = out_dir / "prediction_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    skipped_rows = []
    skipped_pixel_count = 0
    base_counts = Counter(int(row["predicted_category"]) for row in rows)
    retained_counts = Counter()
    prediction_paths = []
    validity_paths = []
    skipped_paths = []
    for tile_name, tile_rows in sorted(rows_by_tile.items()):
        with rasterio.open(
            Path(args.segmentation_dir)
            / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            profile = source.profile.copy()
            pixel_area = abs(source.transform.a * source.transform.e)
        prediction = np.zeros(segmentation.shape, dtype=np.int16)
        validity = np.zeros(segmentation.shape, dtype=np.uint8)
        skipped_mask = np.zeros(segmentation.shape, dtype=np.uint8)
        for row in tile_rows:
            mask_id = int(row["mask_id"])
            mask = segmentation == mask_id
            area_m2 = float(mask.sum() * pixel_area)
            if area_m2 < args.min_area_m2:
                skipped_pixel_count += int(mask.sum())
                skipped_mask[mask] = 1
                skipped_rows.append(
                    {
                        "tile": tile_name,
                        "mask_id": mask_id,
                        "area_m2": area_m2,
                        "base_category": int(row["predicted_category"]),
                        "confidence": float(row["confidence"]),
                    }
                )
                continue
            prediction[mask] = int(row["predicted_category"])
            validity[mask] = 1
            retained_counts[int(row["predicted_category"])] += 1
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
        validity_profile = profile.copy()
        validity_profile.update(dtype="uint8")
        validity_path = map_dir / f"{tile_name}_valid_inference.tif"
        write_raster(validity_path, validity, validity_profile)
        validity_paths.append(validity_path)
        skipped_profile = profile.copy()
        skipped_profile.update(dtype="uint8")
        skipped_path = map_dir / f"{tile_name}_skipped_masks.tif"
        write_raster(skipped_path, skipped_mask, skipped_profile)
        skipped_paths.append(skipped_path)

    prediction_sets = [rasterio.open(path) for path in prediction_paths]
    validity_sets = [rasterio.open(path) for path in validity_paths]
    skipped_sets = [rasterio.open(path) for path in skipped_paths]
    try:
        mosaic, mosaic_transform = merge(
            prediction_sets,
            nodata=0,
            method="max",
        )
        valid_mosaic, _ = merge(
            validity_sets,
            nodata=0,
            method="max",
        )
        skipped_mosaic, _ = merge(
            skipped_sets,
            nodata=0,
            method="max",
        )
        mosaic = mosaic[0].astype(np.int16)
        valid_mosaic = valid_mosaic[0].astype(np.uint8)
        skipped_mosaic = skipped_mosaic[0].astype(np.uint8)
        profile = prediction_sets[0].profile.copy()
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
        valid_profile = profile.copy()
        valid_profile.update(dtype="uint8")
        write_raster(
            out_dir / "valid_inference_mask.tif",
            valid_mosaic,
            valid_profile,
        )
        skipped_profile = profile.copy()
        skipped_profile.update(dtype="uint8")
        write_raster(
            out_dir / "skipped_masks_mask.tif",
            skipped_mosaic,
            skipped_profile,
        )
    finally:
        for dataset in prediction_sets + validity_sets + skipped_sets:
            dataset.close()
    with (out_dir / "skipped_masks.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "tile",
                "mask_id",
                "area_m2",
                "base_category",
                "confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(skipped_rows)
    details = {
        "rule": "mask_area_m2 < min_area_m2 -> nodata",
        "min_area_m2": args.min_area_m2,
        "total_masks": len(rows),
        "retained_masks": len(rows) - len(skipped_rows),
        "skipped_masks": len(skipped_rows),
        "skipped_pixels": int(skipped_pixel_count),
        "valid_inference_pixels": int((valid_mosaic > 0).sum()),
        "base_counts": {
            str(value): int(count)
            for value, count in sorted(base_counts.items())
        },
        "retained_counts": {
            str(value): int(count)
            for value, count in sorted(retained_counts.items())
        },
    }
    (out_dir / "skip_small_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
