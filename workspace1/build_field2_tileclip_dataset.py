#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build field2 samples from annotation pieces clipped by tile boundaries."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--annotations",
        default=r"workspace1\field2\annotations.geojson",
    )
    parser.add_argument("--tile-dir", default=r"output\band4_10m")
    parser.add_argument("--feature-dir", default=r"output_mask\band4_10m")
    parser.add_argument("--out-dir", default=r"workspace1\field2_tileclip")
    return parser.parse_args()


def geometry_bounds(geometry):
    xs = []
    ys = []

    def visit(value):
        if isinstance(value, (list, tuple)):
            if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
                xs.append(float(value[0]))
                ys.append(float(value[1]))
            else:
                for item in value:
                    visit(item)

    visit(geometry["coordinates"])
    if not xs or not ys:
        return None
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
    return (
        np.sum(cell_features * weights[:, None], axis=0).astype(np.float32),
        cell_features.max(axis=0).astype(np.float32),
    )


def main():
    args = parse_args()
    annotations = json.loads(
        Path(args.annotations).read_text(encoding="utf-8")
    )["features"]
    tile_dir = Path(args.tile_dir)
    feature_dir = Path(args.feature_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tile_info = {}
    for tile_path in sorted(tile_dir.glob("*.tif")):
        with rasterio.open(tile_path) as source:
            tile_info[tile_path.stem] = {
                "width": source.width,
                "height": source.height,
                "transform": source.transform,
                "bounds": tuple(source.bounds),
            }
    tile_names = sorted(tile_info)

    feature_maps = {}
    for tile_name in tile_names:
        path = feature_dir / f"{tile_name}_features.npy"
        if path.exists():
            feature_maps[tile_name] = np.load(path)[0].astype(np.float32)

    rows = []
    skipped = []
    annotation_parts = Counter()
    samples_per_class = Counter()
    samples_per_tile = Counter()

    for item in annotations:
        properties = item["properties"]
        geometry = item["geometry"]
        geom_bounds = geometry_bounds(geometry)
        if geom_bounds is None:
            skipped.append(
                {"annotation_id": properties["annotation_id"], "reason": "empty"}
            )
            continue

        candidates = [
            name
            for name in tile_names
            if name in feature_maps
            and intersects(geom_bounds, tile_info[name]["bounds"])
        ]
        found = 0
        for tile_name in candidates:
            info = tile_info[tile_name]
            mask = rasterize(
                [(geometry, 1)],
                out_shape=(info["height"], info["width"]),
                transform=info["transform"],
                fill=0,
                all_touched=False,
                dtype=np.uint8,
            ).astype(bool)
            raster_method = "center"
            if not mask.any():
                mask = rasterize(
                    [(geometry, 1)],
                    out_shape=(info["height"], info["width"]),
                    transform=info["transform"],
                    fill=0,
                    all_touched=True,
                    dtype=np.uint8,
                ).astype(bool)
                raster_method = "all_touched"
            count = int(mask.sum())
            if not count:
                continue
            pooled = pool_features(feature_maps[tile_name], mask)
            if pooled is None:
                continue
            feature_mean, feature_max = pooled
            rows.append(
                {
                    "annotation_id": int(properties["annotation_id"]),
                    "source": properties["source"],
                    "category": int(properties["category"]),
                    "tile": tile_name,
                    "mask_pixels": count,
                    "raster_method": raster_method,
                    "feature_mean": feature_mean,
                    "feature_max": feature_max,
                }
            )
            found += 1
            samples_per_class[int(properties["category"])] += 1
            samples_per_tile[tile_name] += 1
        if found:
            annotation_parts[int(properties["annotation_id"])] = found
        else:
            skipped.append(
                {"annotation_id": properties["annotation_id"], "reason": "no_tile"}
            )

    source_names = sorted({row["source"] for row in rows})
    source_index = {name: index for index, name in enumerate(source_names)}
    features_mean = np.stack([row["feature_mean"] for row in rows]).astype(np.float32)
    features_max = np.stack([row["feature_max"] for row in rows]).astype(np.float32)
    labels = np.asarray([row["category"] for row in rows], dtype=np.int16)
    group_ids = np.asarray([row["annotation_id"] for row in rows], dtype=np.int32)
    tile_indices = np.asarray(
        [tile_names.index(row["tile"]) for row in rows],
        dtype=np.int16,
    )
    source_indices = np.asarray(
        [source_index[row["source"]] for row in rows],
        dtype=np.int8,
    )
    mask_pixels = np.asarray([row["mask_pixels"] for row in rows], dtype=np.int32)

    np.savez_compressed(
        out_dir / "mask_features.npz",
        features_mean=features_mean,
        features_max=features_max,
        labels=labels,
        group_ids=group_ids,
        tile_indices=tile_indices,
        source_indices=source_indices,
        mask_pixels=mask_pixels,
    )

    with (out_dir / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "annotation_id",
                "source",
                "category",
                "tile",
                "mask_pixels",
                "raster_method",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["annotation_id"],
                    row["source"],
                    row["category"],
                    row["tile"],
                    row["mask_pixels"],
                    row["raster_method"],
                ]
            )

    part_distribution = Counter(annotation_parts.values())
    summary = {
        "annotations": len(annotations),
        "objects_with_samples": len(annotation_parts),
        "samples": len(rows),
        "skipped": skipped,
        "classes": sorted(set(labels.tolist())),
        "class_counts": {
            str(key): int(value) for key, value in sorted(samples_per_class.items())
        },
        "tile_counts": dict(sorted(samples_per_tile.items())),
        "tile_names": tile_names,
        "source_names": source_names,
        "annotation_part_distribution": {
            str(key): int(value) for key, value in sorted(part_distribution.items())
        },
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
