#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build an AMG-mask-domain training set from annotated tiles."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize


ANNOTATED_TILES = [
    "tile_r008_c004",
    "tile_r008_c005",
    "tile_r008_c006",
    "tile_r007_c004",
    "tile_r007_c005",
    "tile_r007_c006",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--annotations",
        default=r"workspace1\gt_mask_mlp\annotations.geojson",
    )
    parser.add_argument("--segmentation-dir", default=r"output_mask\band4_10m")
    parser.add_argument(
        "--out-dir",
        default=r"workspace1\gt_mask_mlp\amg_domain",
    )
    parser.add_argument("--min-coverage", type=float, default=0.5)
    parser.add_argument("--min-purity", type=float, default=0.8)
    return parser.parse_args()


def geometry_bounds(geometry):
    xs = []
    ys = []

    def visit(value):
        if isinstance(value, (list, tuple)):
            if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
                xs.append(value[0])
                ys.append(value[1])
            else:
                for item in value:
                    visit(item)

    visit(geometry["coordinates"])
    return min(xs), min(ys), max(xs), max(ys)


def intersects(a, b):
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def pool_features(feature_map, mask, cells_per_side=64):
    height, width = mask.shape
    block_h = height // cells_per_side
    block_w = width // cells_per_side
    coverage = mask.reshape(
        cells_per_side,
        block_h,
        cells_per_side,
        block_w,
    ).mean(axis=(1, 3), dtype=np.float32)
    active = coverage > 0
    if not active.any():
        return None

    rows, cols = np.nonzero(active)
    cell_features = feature_map[:, rows, cols].T
    weights = coverage[rows, cols]
    weights = weights / weights.sum()
    feature_mean = np.sum(cell_features * weights[:, None], axis=0)
    feature_max = cell_features.max(axis=0)
    return feature_mean.astype(np.float32), feature_max.astype(np.float32)


def main():
    args = parse_args()
    annotations = json.loads(
        Path(args.annotations).read_text(encoding="utf-8")
    )["features"]
    annotated = [
        (
            item["geometry"],
            int(item["properties"]["class_id"]) + 1,
            geometry_bounds(item["geometry"]),
        )
        for item in annotations
    ]
    segmentation_dir = Path(args.segmentation_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_mean_rows = []
    feature_max_rows = []
    labels = []
    mask_ids = []
    tile_indices = []
    mask_areas = []
    coverages = []
    purities = []

    for tile_index, tile_name in enumerate(ANNOTATED_TILES):
        with rasterio.open(
            segmentation_dir / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            transform = source.transform
            bounds = tuple(source.bounds)
            shape = segmentation.shape
        feature_map = np.load(
            segmentation_dir / f"{tile_name}_features.npy"
        )[0].astype(np.float32)

        overlapping = [
            (geometry, value)
            for geometry, value, geom_bounds in annotated
            if intersects(geom_bounds, bounds)
        ]
        gt_map = rasterize(
            overlapping,
            out_shape=shape,
            transform=transform,
            fill=0,
            all_touched=False,
            dtype=np.uint8,
        )

        kept = 0
        for mask_id_value in np.unique(segmentation):
            mask_id = int(mask_id_value)
            if mask_id < 0:
                continue
            mask = segmentation == mask_id
            area = int(mask.sum())
            gt_values = gt_map[mask]
            labeled = gt_values > 0
            labeled_count = int(labeled.sum())
            if labeled_count == 0:
                continue
            coverage = labeled_count / area
            farmland = int((gt_values == 2).sum())
            other = int((gt_values == 1).sum())
            purity = max(farmland, other) / labeled_count
            if coverage < args.min_coverage or purity < args.min_purity:
                continue
            pooled = pool_features(feature_map, mask)
            if pooled is None:
                continue
            feature_mean, feature_max = pooled
            label = int(farmland > other)
            feature_mean_rows.append(feature_mean)
            feature_max_rows.append(feature_max)
            labels.append(label)
            mask_ids.append(mask_id)
            tile_indices.append(tile_index)
            mask_areas.append(area)
            coverages.append(coverage)
            purities.append(purity)
            kept += 1
        print(f"{tile_name}: kept={kept}")

    features_mean = np.stack(feature_mean_rows).astype(np.float32)
    features_max = np.stack(feature_max_rows).astype(np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    tile_indices = np.asarray(tile_indices, dtype=np.int8)
    output_path = out_dir / "mask_features.npz"
    np.savez_compressed(
        output_path,
        features_mean=features_mean,
        features_max=features_max,
        labels=labels,
        mask_ids=np.asarray(mask_ids, dtype=np.int32),
        tile_indices=tile_indices,
        mask_areas=np.asarray(mask_areas, dtype=np.int32),
        coverage=np.asarray(coverages, dtype=np.float32),
        purity=np.asarray(purities, dtype=np.float32),
    )

    summary = {
        "samples": int(len(labels)),
        "farmland": int((labels == 1).sum()),
        "other": int((labels == 0).sum()),
        "tile_names": ANNOTATED_TILES,
        "samples_per_tile": {
            name: int((tile_indices == index).sum())
            for index, name in enumerate(ANNOTATED_TILES)
        },
        "min_coverage": args.min_coverage,
        "min_purity": args.min_purity,
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
