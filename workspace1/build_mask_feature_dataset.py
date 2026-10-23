#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rasterize gt polygons and pool SAM feature maps into mask descriptors."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.features import rasterize


TILE_NAMES = [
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
    parser.add_argument("--tile-dir", default=r"output\band4_10m")
    parser.add_argument("--feature-dir", default=r"output_mask\band4_10m")
    parser.add_argument("--out-dir", default=r"workspace1\gt_mask_mlp")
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
    return min(xs), min(ys), max(xs), max(ys)


def bounds_intersect(a, b):
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def pool_feature(feature_map, mask, cells_per_side=64):
    height, width = mask.shape
    block_h = height // cells_per_side
    block_w = width // cells_per_side
    coverage = mask.reshape(
        cells_per_side, block_h, cells_per_side, block_w
    ).mean(axis=(1, 3), dtype=np.float32)

    active = coverage > 0
    if not active.any():
        raise ValueError("mask has no active feature cell")

    rows, cols = np.nonzero(active)
    cell_features = feature_map[:, rows, cols].T
    weights = coverage[rows, cols]
    weights = weights / weights.sum()

    feature_mean = np.sum(cell_features * weights[:, None], axis=0)
    feature_max = cell_features.max(axis=0)
    return feature_mean.astype(np.float32), feature_max.astype(np.float32), coverage


def make_preview(tile_masks, out_path):
    panel_size = 256
    canvas = Image.new("RGB", (panel_size * 3, panel_size * 2), (0, 0, 0))
    palette = {0: (0, 0, 0), 1: (64, 196, 64), 2: (230, 80, 70)}
    draw = ImageDraw.Draw(canvas)

    for index, tile_name in enumerate(TILE_NAMES):
        label_map = tile_masks.get(tile_name)
        row, col = divmod(index, 3)
        if label_map is None:
            continue
        small_size = panel_size
        factor_y = label_map.shape[0] // small_size
        factor_x = label_map.shape[1] // small_size
        small = label_map.reshape(
            small_size,
            factor_y,
            small_size,
            factor_x,
        ).max(axis=(1, 3))
        rgb = np.zeros((small_size, small_size, 3), dtype=np.uint8)
        for value, color in palette.items():
            rgb[small == value] = color
        image = Image.fromarray(rgb)
        canvas.paste(image, (col * panel_size, row * panel_size))
        draw.text(
            (col * panel_size + 8, row * panel_size + 8),
            tile_name,
            fill=(255, 255, 255),
        )

    canvas.save(out_path)


def main():
    args = parse_args()
    tile_dir = Path(args.tile_dir)
    feature_dir = Path(args.feature_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    annotations = json.loads(
        Path(args.annotations).read_text(encoding="utf-8")
    )["features"]

    tile_info = {}
    for tile_name in TILE_NAMES:
        with rasterio.open(tile_dir / f"{tile_name}.tif") as source:
            tile_info[tile_name] = {
                "width": source.width,
                "height": source.height,
                "transform": source.transform,
                "bounds": tuple(source.bounds),
            }

    feature_maps = {
        tile_name: np.load(feature_dir / f"{tile_name}_features.npy")[0].astype(
            np.float32
        )
        for tile_name in TILE_NAMES
    }

    tile_class_masks = {
        tile_name: np.zeros(
            (tile_info[tile_name]["height"], tile_info[tile_name]["width"]),
            dtype=np.uint8,
        )
        for tile_name in TILE_NAMES
    }

    features_mean = []
    features_max = []
    masks_64 = []
    labels = []
    source_types = []
    annotation_ids = []
    source_ids = []
    tile_indices = []
    mask_pixels = []
    shape_areas = []
    active_cells = []
    empty_annotations = []
    samples_per_tile = Counter()
    samples_per_tile_class = defaultdict(Counter)

    for item in annotations:
        properties = item["properties"]
        geometry = item["geometry"]
        geom_bounds = geometry_bounds(geometry)
        candidates = [
            tile_name
            for tile_name in TILE_NAMES
            if bounds_intersect(geom_bounds, tile_info[tile_name]["bounds"])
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
            pixel_count = int(mask.sum())
            if pixel_count and (best is None or pixel_count > best[0]):
                best = (pixel_count, tile_name, mask)

        if best is None:
            empty_annotations.append(properties["annotation_id"])
            continue

        pixel_count, tile_name, mask = best
        feature_mean, feature_max, coverage = pool_feature(
            feature_maps[tile_name],
            mask,
        )

        class_id = int(properties["class_id"])
        tile_index = TILE_NAMES.index(tile_name)
        features_mean.append(feature_mean)
        features_max.append(feature_max)
        masks_64.append(np.clip(coverage * 255.0, 0, 255).astype(np.uint8))
        labels.append(class_id)
        source_types.append(int(properties["source_type"]))
        annotation_ids.append(int(properties["annotation_id"]))
        source_ids.append(int(properties["source_id"]))
        tile_indices.append(tile_index)
        mask_pixels.append(pixel_count)
        shape_areas.append(float(properties["shape_area_m2"]))
        active_cells.append(int((coverage > 0).sum()))
        samples_per_tile[tile_name] += 1
        samples_per_tile_class[tile_name][class_id] += 1

        tile_class_masks[tile_name][mask] = 2 if class_id == 0 else 1

    features_mean = np.stack(features_mean).astype(np.float32)
    features_max = np.stack(features_max).astype(np.float32)
    masks_64 = np.stack(masks_64).astype(np.uint8)
    labels = np.asarray(labels, dtype=np.int64)
    source_types = np.asarray(source_types, dtype=np.int16)
    annotation_ids = np.asarray(annotation_ids, dtype=np.int32)
    source_ids = np.asarray(source_ids, dtype=np.int32)
    tile_indices = np.asarray(tile_indices, dtype=np.int8)
    mask_pixels = np.asarray(mask_pixels, dtype=np.int32)
    shape_areas = np.asarray(shape_areas, dtype=np.float32)
    active_cells = np.asarray(active_cells, dtype=np.int32)

    np.savez_compressed(
        out_dir / "mask_features.npz",
        features_mean=features_mean,
        features_max=features_max,
        masks_64=masks_64,
        labels=labels,
        source_types=source_types,
        annotation_ids=annotation_ids,
        source_ids=source_ids,
        tile_indices=tile_indices,
        mask_pixels=mask_pixels,
        shape_areas_m2=shape_areas,
        active_feature_cells=active_cells,
    )

    with (out_dir / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "annotation_id",
                "source_id",
                "tile",
                "source_type",
                "class_id",
                "class_name",
                "shape_area_m2",
                "mask_pixels",
                "active_feature_cells",
            ]
        )
        for index in range(len(labels)):
            writer.writerow(
                [
                    int(annotation_ids[index]),
                    int(source_ids[index]),
                    TILE_NAMES[int(tile_indices[index])],
                    int(source_types[index]),
                    int(labels[index]),
                    "farmland" if labels[index] else "other",
                    float(shape_areas[index]),
                    int(mask_pixels[index]),
                    int(active_cells[index]),
                ]
            )

    summary = {
        "annotations_total": len(annotations),
        "samples_total": int(len(labels)),
        "dropped_empty_annotations": empty_annotations,
        "class_counts": {
            "farmland": int((labels == 1).sum()),
            "other": int((labels == 0).sum()),
        },
        "source_type_counts": {
            str(key): int(value)
            for key, value in sorted(Counter(source_types.tolist()).items())
        },
        "samples_per_tile": {
            tile_name: {
                "total": int(samples_per_tile[tile_name]),
                "farmland": int(samples_per_tile_class[tile_name][1]),
                "other": int(samples_per_tile_class[tile_name][0]),
            }
            for tile_name in TILE_NAMES
        },
        "mask_pixel_stats": {
            "min": int(mask_pixels.min()),
            "median": float(np.median(mask_pixels)),
            "mean": float(mask_pixels.mean()),
            "max": int(mask_pixels.max()),
        },
        "shape_area_m2_stats": {
            "min": float(shape_areas.min()),
            "median": float(np.median(shape_areas)),
            "mean": float(shape_areas.mean()),
            "max": float(shape_areas.max()),
        },
        "active_feature_cells_stats": {
            "min": int(active_cells.min()),
            "median": float(np.median(active_cells)),
            "mean": float(active_cells.mean()),
            "max": int(active_cells.max()),
        },
        "tiles": TILE_NAMES,
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    make_preview(tile_class_masks, out_dir / "gt_masks_preview.png")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved dataset: {out_dir / 'mask_features.npz'}")
    print(f"Saved preview: {out_dir / 'gt_masks_preview.png'}")


if __name__ == "__main__":
    main()
