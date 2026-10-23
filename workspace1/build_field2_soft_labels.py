#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build soft class targets for all retained annotated AMG masks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default=r"workspace13_train_test\train_dataset",
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace13_train_test\train_input",
    )
    parser.add_argument(
        "--annotations",
        default=(
            r"workspace10-final\hsi_sam_masks_80_20"
            r"\annotations.geojson"
        ),
    )
    return parser.parse_args()


def geometry_bounds(geometry):
    if not geometry:
        return None
    xs = []
    ys = []

    def visit(value):
        if isinstance(value, (list, tuple)):
            if len(value) == 2 and all(
                isinstance(item, (int, float)) for item in value
            ):
                xs.append(float(value[0]))
                ys.append(float(value[1]))
            else:
                for item in value:
                    visit(item)

    visit(geometry.get("coordinates", []))
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def bounds_intersect(first, second):
    return not (
        first[2] <= second[0]
        or first[0] >= second[2]
        or first[3] <= second[1]
        or first[1] >= second[3]
    )


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    segmentation_dir = Path(args.segmentation_dir)
    rows = list(
        csv.DictReader(
            (data_dir / "samples.csv").open(encoding="utf-8")
        )
    )
    annotations = json.loads(
        Path(args.annotations).read_text(encoding="utf-8")
    )["features"]
    annotation_items = []
    category_values = set()
    for item in annotations:
        geometry = item.get("geometry")
        bounds = geometry_bounds(geometry)
        if bounds is None:
            continue
        category = int(float(item["properties"]["category"]))
        if category <= 0:
            continue
        category_values.add(category)
        annotation_items.append(
            {
                "geometry": geometry,
                "category": category,
                "bounds": bounds,
            }
        )
    class_values = sorted(category_values)
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }

    rows_by_tile = {}
    for row in rows:
        rows_by_tile.setdefault(row["tile"], []).append(row)
    soft_by_key = {}
    missing = []
    max_counts = []
    for tile_name, tile_rows in sorted(rows_by_tile.items()):
        segmentation_path = (
            segmentation_dir / f"{tile_name}_segmentation.tif"
        )
        with rasterio.open(segmentation_path) as source:
            segmentation = source.read(1)
            transform = source.transform
            bounds = tuple(source.bounds)
            shape = segmentation.shape
        overlapping = [
            item
            for item in annotation_items
            if bounds_intersect(item["bounds"], bounds)
        ]
        category_map = rasterize(
            [
                (item["geometry"], item["category"])
                for item in overlapping
            ],
            out_shape=shape,
            transform=transform,
            fill=0,
            all_touched=False,
            dtype=np.uint16,
        )
        for row in tile_rows:
            mask_id = int(row["mask_id"])
            values = category_map[segmentation == mask_id]
            values = values[values > 0]
            if values.size == 0:
                missing.append((tile_name, mask_id))
                continue
            counts = np.bincount(
                values,
                minlength=max(class_values) + 1,
            )
            distribution = np.asarray(
                [
                    counts[class_value]
                    for class_value in class_values
                ],
                dtype=np.float64,
            )
            distribution /= distribution.sum()
            soft_by_key[(tile_name, mask_id)] = distribution.astype(
                np.float32
            )
            max_counts.append(int(counts.max()))

    soft_labels = np.stack(
        [
            soft_by_key[(row["tile"], int(row["mask_id"]))]
            for row in rows
        ]
    ).astype(np.float32)
    if missing:
        raise ValueError(f"masks without annotation pixels: {missing[:10]}")
    hard_indices = soft_labels.argmax(axis=1)
    hard_categories = np.asarray(
        [class_values[int(index)] for index in hard_indices],
        dtype=np.int16,
    )
    np.savez_compressed(
        data_dir / "soft_targets.npz",
        soft_labels=soft_labels,
        class_values=np.asarray(class_values, dtype=np.int16),
        hard_categories=hard_categories,
    )
    summary = {
        "samples": int(len(rows)),
        "class_values": class_values,
        "missing_masks": missing,
        "soft_label_shape": list(soft_labels.shape),
        "rows_with_multiple_classes": int(
            ((soft_labels > 0).sum(axis=1) > 1).sum()
        ),
        "one_hot_equivalent_rows": int(
            ((soft_labels > 0).sum(axis=1) == 1).sum()
        ),
        "max_class_pixels": {
            "min": int(min(max_counts)),
            "median": float(np.median(max_counts)),
            "max": int(max(max_counts)),
        },
    }
    (data_dir / "soft_target_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
