#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the multiclass field2 dataset from SAM tile features."""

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
    parser.add_argument("--out-dir", default=r"workspace1\field2")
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
    annotation_payload = json.loads(
        Path(args.annotations).read_text(encoding="utf-8")
    )
    annotations = annotation_payload["features"]
    tile_dir = Path(args.tile_dir)
    feature_dir = Path(args.feature_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tile_info = {}
    for tile_path in sorted(tile_dir.glob("*.tif")):
        with rasterio.open(tile_path) as source:
            tile_info[tile_path.stem] = {
                "path": tile_path,
                "width": source.width,
                "height": source.height,
                "transform": source.transform,
                "bounds": tuple(source.bounds),
            }
    tile_names = sorted(tile_info)
    tile_index = {name: index for index, name in enumerate(tile_names)}

    feature_maps = {}
    for tile_name in tile_names:
        feature_path = feature_dir / f"{tile_name}_features.npy"
        if feature_path.exists():
            feature_maps[tile_name] = np.load(feature_path)[0].astype(np.float32)

    features_mean = []
    features_max = []
    labels = []
    annotation_ids = []
    source_names = []
    tile_indices = []
    mask_pixels = []
    shape_areas = []
    skipped = []
    samples_per_class = Counter()
    samples_per_source = Counter()
    samples_per_tile = Counter()

    for item in annotations:
        properties = item["properties"]
        geometry = item["geometry"]
        geom_bounds = geometry_bounds(geometry)
        if geom_bounds is None:
            skipped.append(
                {
                    "annotation_id": int(properties["annotation_id"]),
                    "source": properties["source"],
                    "reason": "empty_geometry",
                }
            )
            continue
        candidates = [
            name
            for name in tile_names
            if name in feature_maps
            and intersects(geom_bounds, tile_info[name]["bounds"])
        ]
        best = None
        for tile_name in candidates:
            info = tile_info[tile_name]
            mask = rasterize(
                [(geometry, 1)],
                out_shape=(info["height"], info["width"]),
                transform=info["transform"],
                fill=0,
                all_touched=True,
                dtype=np.uint8,
            ).astype(bool)
            count = int(mask.sum())
            if count and (best is None or count > best[0]):
                best = (count, tile_name, mask)
        if best is None:
            skipped.append(
                {
                    "annotation_id": int(properties["annotation_id"]),
                    "source": properties["source"],
                }
            )
            continue

        pixel_count, tile_name, mask = best
        pooled = pool_features(feature_maps[tile_name], mask)
        if pooled is None:
            skipped.append(
                {
                    "annotation_id": int(properties["annotation_id"]),
                    "source": properties["source"],
                }
            )
            continue

        feature_mean, feature_max = pooled
        category = int(properties["category"])
        features_mean.append(feature_mean)
        features_max.append(feature_max)
        labels.append(category)
        annotation_ids.append(int(properties["annotation_id"]))
        source_names.append(properties["source"])
        tile_indices.append(tile_index[tile_name])
        mask_pixels.append(pixel_count)
        shape_areas.append(float(pixel_count * abs(
            tile_info[tile_name]["transform"].a
            * tile_info[tile_name]["transform"].e
        )))
        samples_per_class[category] += 1
        samples_per_source[properties["source"]] += 1
        samples_per_tile[tile_name] += 1

    features_mean = np.stack(features_mean).astype(np.float32)
    features_max = np.stack(features_max).astype(np.float32)
    labels = np.asarray(labels, dtype=np.int16)
    annotation_ids = np.asarray(annotation_ids, dtype=np.int32)
    tile_indices = np.asarray(tile_indices, dtype=np.int16)
    mask_pixels = np.asarray(mask_pixels, dtype=np.int32)
    shape_areas = np.asarray(shape_areas, dtype=np.float32)
    source_index = {
        source: index
        for index, source in enumerate(sorted(set(source_names)))
    }
    source_indices = np.asarray(
        [source_index[source] for source in source_names],
        dtype=np.int8,
    )

    np.savez_compressed(
        out_dir / "mask_features.npz",
        features_mean=features_mean,
        features_max=features_max,
        labels=labels,
        annotation_ids=annotation_ids,
        source_indices=source_indices,
        tile_indices=tile_indices,
        mask_pixels=mask_pixels,
        shape_areas_m2=shape_areas,
    )

    with (out_dir / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "annotation_id",
                "source",
                "tile",
                "category",
                "mask_pixels",
                "shape_area_m2",
            ]
        )
        for index in range(len(labels)):
            writer.writerow(
                [
                    int(annotation_ids[index]),
                    sorted(source_index, key=source_index.get)[
                        int(source_indices[index])
                    ],
                    tile_names[int(tile_indices[index])],
                    int(labels[index]),
                    int(mask_pixels[index]),
                    float(shape_areas[index]),
                ]
            )

    summary = {
        "annotations": len(annotations),
        "samples": int(len(labels)),
        "skipped": skipped,
        "classes": sorted(set(labels.tolist())),
        "class_counts": {
            str(key): int(value) for key, value in sorted(samples_per_class.items())
        },
        "source_counts": dict(samples_per_source),
        "tile_counts": dict(sorted(samples_per_tile.items())),
        "tile_names": tile_names,
        "source_names": sorted(source_index, key=source_index.get),
        "feature_shape": list(features_mean.shape),
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
