#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Augment mask features with SAM variability and HSI quantiles."""

import argparse
import json
import os
from pathlib import Path

_PROJ_DATA = (
    Path(__file__).resolve().parents[1]
    / ".venv"
    / "Lib"
    / "site-packages"
    / "rasterio"
    / "proj_data"
)
if _PROJ_DATA.exists():
    os.environ["PROJ_LIB"] = str(_PROJ_DATA)
    os.environ["PROJ_DATA"] = str(_PROJ_DATA)

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-npz", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--segmentation-dir", required=True)
    parser.add_argument("--sam-feature-dir", required=True)
    parser.add_argument(
        "--hyperspectral",
        default=r"F:\桌面\数据\源数据\band72_38m.tif",
    )
    parser.add_argument("--hyperspectral-crs", default="EPSG:4547")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def source_window_for_tile(source, tile_bounds, tile_crs, source_crs):
    transformed = transform_bounds(
        tile_crs,
        source_crs,
        *tile_bounds,
        densify_pts=21,
    )
    raw = from_bounds(
        *transformed,
        transform=source.transform,
    ).round_offsets().round_lengths()
    col_start = max(0, int(np.floor(raw.col_off)) - 2)
    row_start = max(0, int(np.floor(raw.row_off)) - 2)
    col_end = min(
        source.width,
        int(np.ceil(raw.col_off + raw.width)) + 2,
    )
    row_end = min(
        source.height,
        int(np.ceil(raw.row_off + raw.height)) + 2,
    )
    return Window(
        col_off=col_start,
        row_off=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )


def warp_hsi(
    source,
    source_crs,
    bounds,
    crs,
    transform,
    height,
    width,
):
    window = source_window_for_tile(
        source,
        bounds,
        crs,
        source_crs,
    )
    data = source.read(window=window)
    destination = np.zeros((source.count, height, width), dtype=np.float32)
    reproject(
        source=data,
        destination=destination,
        src_transform=source.window_transform(window),
        src_crs=source_crs,
        src_nodata=0,
        dst_transform=transform,
        dst_crs=crs,
        dst_nodata=0,
        resampling=Resampling.bilinear,
        num_threads=2,
    )
    return destination


def sam_std(feature_map, mask, cells_per_side=64):
    height, width = mask.shape
    coverage = mask.reshape(
        cells_per_side,
        height // cells_per_side,
        cells_per_side,
        width // cells_per_side,
    ).mean(axis=(1, 3), dtype=np.float32)
    active = coverage > 0
    rows, cols = np.nonzero(active)
    values = feature_map[:, rows, cols].T
    weights = coverage[rows, cols]
    weights /= weights.sum()
    mean = np.sum(values * weights[:, None], axis=0)
    variance = np.sum(
        weights[:, None] * (values - mean) ** 2,
        axis=0,
    )
    return np.sqrt(np.maximum(variance, 0)).astype(np.float32)


def main():
    args = parse_args()
    data = np.load(args.features_npz)
    tile_names = json.loads(
        Path(args.summary).read_text(encoding="utf-8")
    )["tiles"]
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    sam_features = data["sam_features"].astype(np.float32)
    hsi_features = data["hyperspectral_features"].astype(np.float32)
    source_crs = CRS.from_user_input(args.hyperspectral_crs)

    indices_by_tile = {}
    for index, tile_index in enumerate(tile_indices.tolist()):
        indices_by_tile.setdefault(int(tile_index), []).append(index)
    sam_std_rows = [None] * len(mask_ids)
    q10_rows = [None] * len(mask_ids)
    q50_rows = [None] * len(mask_ids)
    q90_rows = [None] * len(mask_ids)

    with rasterio.open(args.hyperspectral) as hyperspectral:
        for tile_index, indices in sorted(indices_by_tile.items()):
            tile_name = tile_names[tile_index]
            with rasterio.open(
                Path(args.segmentation_dir)
                / f"{tile_name}_segmentation.tif"
            ) as source:
                segmentation = source.read(1)
                transform = source.transform
                crs = source.crs
                bounds = tuple(source.bounds)
                height = source.height
                width = source.width
            feature_map = np.load(
                Path(args.sam_feature_dir)
                / f"{tile_name}_features.npy"
            )[0].astype(np.float32)
            hsi = warp_hsi(
                hyperspectral,
                source_crs,
                bounds,
                crs,
                transform,
                height,
                width,
            )
            valid_hsi = np.any(hsi != 0, axis=0)
            for index in indices:
                mask = segmentation == int(mask_ids[index])
                sam_std_rows[index] = sam_std(feature_map, mask)
                hsi_mask = mask & valid_hsi
                values = hsi[:, hsi_mask].T.astype(np.float32)
                quantiles = np.quantile(
                    values,
                    [0.10, 0.50, 0.90],
                    axis=0,
                ).astype(np.float32)
                q10_rows[index] = quantiles[0]
                q50_rows[index] = quantiles[1]
                q90_rows[index] = quantiles[2]
            print(f"{tile_name}: augmented {len(indices)} masks")

    sam_std_array = np.stack(sam_std_rows).astype(np.float32)
    hsi_q10 = np.stack(q10_rows).astype(np.float32)
    hsi_q50 = np.stack(q50_rows).astype(np.float32)
    hsi_q90 = np.stack(q90_rows).astype(np.float32)
    extended = np.concatenate(
        [
            sam_features,
            sam_std_array,
            hsi_features,
            hsi_q10,
            hsi_q50,
            hsi_q90,
        ],
        axis=1,
    ).astype(np.float32)
    payload = {
        "features": extended,
        "sam_features_extended": np.concatenate(
            [sam_features, sam_std_array],
            axis=1,
        ).astype(np.float32),
        "hsi_features_extended": np.concatenate(
            [hsi_features, hsi_q10, hsi_q50, hsi_q90],
            axis=1,
        ).astype(np.float32),
        "mask_ids": mask_ids,
        "tile_indices": tile_indices,
    }
    for key in (
        "labels",
        "group_ids",
        "annotation_ids",
        "source_indices",
        "mask_areas",
    ):
        if key in data:
            payload[key] = data[key]
    np.savez_compressed(args.out, **payload)
    summary = {
        "samples": int(len(extended)),
        "feature_dim": int(extended.shape[1]),
        "sam_mean_max": 512,
        "sam_std": 256,
        "hsi_mean_std": 144,
        "hsi_quantiles": 216,
        "output": str(Path(args.out).resolve()),
    }
    Path(args.out).with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
