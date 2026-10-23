#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export validation plot predictions as categorical and per-class GeoTIFFs."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge


DEFAULT_ROOT = r"workspace10-final\hsi_sam_masks_80_20"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    input_dir = root / "pixel_accuracy" / "validation_prediction_maps"
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else root / "predicted_plots_tif"
    )
    class_dir = out_dir / "by_class"
    class_dir.mkdir(parents=True, exist_ok=True)

    prediction_paths = sorted(input_dir.glob("*_validation_prediction.tif"))
    if not prediction_paths:
        raise ValueError(f"no validation prediction maps in {input_dir}")

    metrics = json.loads(
        (root / "metrics.json").read_text(encoding="utf-8")
    )
    annotations = json.loads(
        (root / "annotations.geojson").read_text(encoding="utf-8")
    )["features"]
    class_values = sorted(
        {
            int(value)
            for value in metrics["class_values"]
        }
        | {
            int(float(item["properties"]["category"]))
            for item in annotations
            if int(float(item["properties"]["category"])) > 0
        }
    )
    prediction_rows = [
        row
        for row in csv.DictReader(
            (root / "predictions.csv").open(encoding="utf-8")
        )
        if row["split"] == "validation"
    ]
    predicted_mask_counts = Counter(
        int(row["predicted_category"]) for row in prediction_rows
    )

    datasets = [rasterio.open(path) for path in prediction_paths]
    try:
        categorical, categorical_transform = merge(
            datasets,
            nodata=0,
            method="max",
        )
        categorical = categorical[0].astype(np.int16)
        reference = datasets[0]
        reference_profile = reference.profile.copy()
        reference_profile.update(
            transform=categorical_transform,
            height=categorical.shape[0],
            width=categorical.shape[1],
        )
        with rasterio.open(
            out_dir / "predicted_category_mosaic.tif",
            "w",
            **{
                **reference_profile,
                "driver": "GTiff",
                "dtype": "int16",
                "count": 1,
                "nodata": 0,
                "compress": "deflate",
                "predictor": 2,
                "BIGTIFF": "IF_SAFER",
            },
        ) as destination:
            destination.write(categorical, 1)

        class_pixel_counts = {}
        for class_value in class_values:
            binary = (categorical == class_value).astype(np.uint8)
            profile = reference_profile.copy()
            profile.update(
                driver="GTiff",
                dtype="uint8",
                count=1,
                nodata=0,
                compress="deflate",
                predictor=2,
                BIGTIFF="IF_SAFER",
            )
            output_path = class_dir / f"class_{class_value:02d}.tif"
            with rasterio.open(
                output_path,
                "w",
                **profile,
            ) as destination:
                destination.write(binary, 1)
            class_pixel_counts[int(class_value)] = int(binary.sum())

        rows = []
        for class_value in class_values:
            rows.append(
                {
                    "category": int(class_value),
                    "validation_predicted_masks": int(
                        predicted_mask_counts[class_value]
                    ),
                    "predicted_pixels": class_pixel_counts[class_value],
                    "tif": str(
                        (
                            class_dir / f"class_{class_value:02d}.tif"
                        ).relative_to(out_dir)
                    ),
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
                    "validation_predicted_masks",
                    "predicted_pixels",
                    "tif",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        details = {
            "source": str(input_dir.resolve()),
            "output": str(out_dir.resolve()),
            "validation_tiles": len(prediction_paths),
            "validation_masks": len(prediction_rows),
            "categorical_mosaic": "predicted_category_mosaic.tif",
            "class_values": class_values,
            "classes": rows,
            "note": (
                "Categorical mosaic stores the predicted category. "
                "Each by_class TIF stores 1 where the pixel is predicted "
                "to belong to that category and 0 otherwise."
            ),
        }
        (out_dir / "predicted_class_summary.json").write_text(
            json.dumps(details, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        readme = (
            "# Predicted validation plots by class\n\n"
            f"- Source validation masks: {len(prediction_rows)}\n"
            f"- Source tiles with predictions: {len(prediction_paths)}\n"
            "- `predicted_category_mosaic.tif`: categorical prediction "
            "with class values.\n"
            "- `by_class/class_XX.tif`: binary class mask, 1 is predicted "
            "for that class and 0 is background.\n"
        )
        (out_dir / "README.md").write_text(readme, encoding="utf-8")

        print(json.dumps(details, ensure_ascii=False, indent=2))
    finally:
        for dataset in datasets:
            dataset.close()


if __name__ == "__main__":
    main()
