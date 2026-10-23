#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract per-object hyperspectral statistics from band72_38m.tif."""

import os
from pathlib import Path

os.environ["PROJ_LIB"] = (
    r"F:\Users\MECHREV\miniconda3\Lib\site-packages\rasterio\proj_data"
)

import json
from collections import Counter

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import from_bounds


ANNOTATIONS = Path(r"workspace1\field2\annotations.geojson")
RASTER_PATH = Path(r"F:\桌面\数据\源数据\band72_38m.tif")
OUT_DIR = Path(r"workspace1\field2_spectral")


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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    annotations = payload["features"]
    source_crs = CRS.from_epsg(32650)

    with rasterio.open(RASTER_PATH) as source:
        union_bounds = transform_bounds(
            source_crs,
            source.crs,
            417880.0,
            3295700.210397087,
            449048.6047669295,
            3322159.6646,
            densify_pts=21,
        )
        window = from_bounds(
            *union_bounds,
            transform=source.transform,
        ).round_offsets().round_lengths()
        data = source.read(window=window)
        transform = source.window_transform(window)
        raster_crs = source.crs
        raster_height = data.shape[1]
        raster_width = data.shape[2]

    valid_pixels = np.any(data != 0, axis=0)
    features_mean = []
    features_std = []
    labels = []
    group_ids = []
    source_indices = []
    mask_pixels = []
    skipped = []
    source_names = ["field2p1", "field2p2", "field2p3"]
    source_index = {name: index for index, name in enumerate(source_names)}

    for item in annotations:
        properties = item["properties"]
        source_geometry = item["geometry"]
        if geometry_bounds(source_geometry) is None:
            skipped.append(
                {
                    "annotation_id": properties["annotation_id"],
                    "reason": "empty_geometry",
                }
            )
            continue

        geometry = transform_geom(
            source_crs,
            raster_crs,
            source_geometry,
            precision=-1,
        )
        mask = rasterize(
            [(geometry, 1)],
            out_shape=(raster_height, raster_width),
            transform=transform,
            fill=0,
            all_touched=False,
            dtype=np.uint8,
        ).astype(bool)
        if not mask.any():
            mask = rasterize(
                [(geometry, 1)],
                out_shape=(raster_height, raster_width),
                transform=transform,
                fill=0,
                all_touched=True,
                dtype=np.uint8,
            ).astype(bool)
        mask &= valid_pixels
        pixel_count = int(mask.sum())
        if pixel_count == 0:
            skipped.append(
                {
                    "annotation_id": properties["annotation_id"],
                    "reason": "no_valid_hyperspectral_pixels",
                }
            )
            continue

        pixels = data[:, mask].T.astype(np.float32)
        features_mean.append(pixels.mean(axis=0))
        features_std.append(pixels.std(axis=0))
        labels.append(int(properties["category"]))
        group_ids.append(int(properties["annotation_id"]))
        source_indices.append(source_index[properties["source"]])
        mask_pixels.append(pixel_count)

    features_mean = np.stack(features_mean).astype(np.float32)
    features_std = np.stack(features_std).astype(np.float32)
    labels = np.asarray(labels, dtype=np.int16)
    group_ids = np.asarray(group_ids, dtype=np.int32)
    source_indices = np.asarray(source_indices, dtype=np.int8)
    mask_pixels = np.asarray(mask_pixels, dtype=np.int32)

    np.savez_compressed(
        OUT_DIR / "spectral_features.npz",
        features_mean=features_mean,
        features_std=features_std,
        labels=labels,
        group_ids=group_ids,
        source_indices=source_indices,
        mask_pixels=mask_pixels,
    )
    summary = {
        "annotations": len(annotations),
        "samples": int(len(labels)),
        "skipped": skipped,
        "bands": int(features_mean.shape[1]),
        "feature_dim": int(features_mean.shape[1] * 2),
        "class_counts": {
            str(key): int(value) for key, value in sorted(Counter(labels.tolist()).items())
        },
        "source_names": source_names,
        "mask_pixel_stats": {
            "min": int(mask_pixels.min()),
            "median": float(np.median(mask_pixels)),
            "mean": float(mask_pixels.mean()),
            "max": int(mask_pixels.max()),
        },
        "zero_variance_bands": [
            index + 1
            for index in range(features_mean.shape[1])
            if float(features_mean[:, index].std()) == 0.0
            and float(features_std[:, index].max()) == 0.0
        ],
    }
    (OUT_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
