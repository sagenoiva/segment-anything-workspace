#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract SAM and hyperspectral features for every unlabeled AMG mask."""

import argparse
import csv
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


DEFAULT_AMG_DIR = r"workspace11_field2p4\amg"
DEFAULT_OUT_DIR = r"workspace11_field2p4\features"
DEFAULT_HYPERSPECTRAL = r"F:\桌面\数据\源数据\band72_38m.tif"
SEGMENTATION_SUFFIX = "_segmentation.tif"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--amg-dir", default=DEFAULT_AMG_DIR)
    parser.add_argument("--tile-dir", default=r"output\band4_10m")
    parser.add_argument("--hyperspectral", default=DEFAULT_HYPERSPECTRAL)
    parser.add_argument("--hyperspectral-crs", default="EPSG:4547")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--resampling",
        choices=["nearest", "bilinear"],
        default="bilinear",
    )
    return parser.parse_args()


def discover_tiles(tile_dir, amg_dir):
    tiles = []
    for segmentation_path in sorted(
        amg_dir.glob(f"*{SEGMENTATION_SUFFIX}")
    ):
        tile_name = segmentation_path.name[: -len(SEGMENTATION_SUFFIX)]
        tile_path = tile_dir / f"{tile_name}.tif"
        feature_path = amg_dir / f"{tile_name}_features.npy"
        if not tile_path.exists() or not feature_path.exists():
            raise ValueError(f"missing tile/features for {tile_name}")
        tiles.append(
            {
                "name": tile_name,
                "tile_path": tile_path,
                "segmentation_path": segmentation_path,
                "feature_path": feature_path,
            }
        )
    if not tiles:
        raise ValueError(f"no AMG outputs in {amg_dir}")
    return tiles


def pool_sam_features(feature_map, mask, cells_per_side=64):
    height, width = mask.shape
    if height % cells_per_side or width % cells_per_side:
        raise ValueError("SAM mask is not divisible by feature grid")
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
    mean = np.sum(cell_features * weights[:, None], axis=0)
    maximum = cell_features.max(axis=0)
    return (
        mean.astype(np.float32),
        maximum.astype(np.float32),
        int(active.sum()),
    )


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
    if col_end <= col_start or row_end <= row_start:
        raise ValueError(f"tile outside hyperspectral raster: {transformed}")
    return Window(
        col_off=col_start,
        row_off=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )


def warp_hyperspectral_to_tile(
    source,
    source_crs,
    tile_bounds,
    tile_crs,
    tile_transform,
    height,
    width,
    resampling,
):
    window = source_window_for_tile(
        source,
        tile_bounds,
        tile_crs,
        source_crs,
    )
    source_data = source.read(window=window)
    destination = np.zeros((source.count, height, width), dtype=np.float32)
    reproject(
        source=source_data,
        destination=destination,
        src_transform=source.window_transform(window),
        src_crs=source_crs,
        src_nodata=0,
        dst_transform=tile_transform,
        dst_crs=tile_crs,
        dst_nodata=0,
        resampling=(
            Resampling.bilinear
            if resampling == "bilinear"
            else Resampling.nearest
        ),
        num_threads=2,
    )
    return destination


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = discover_tiles(Path(args.tile_dir), Path(args.amg_dir))
    source_crs = CRS.from_user_input(args.hyperspectral_crs)

    sam_mean_rows = []
    sam_max_rows = []
    hsi_mean_rows = []
    hsi_std_rows = []
    mask_ids = []
    tile_indices = []
    mask_areas = []
    active_sam_cells = []
    hsi_pixel_counts = []
    sample_rows = []
    tile_summaries = {}

    with rasterio.open(args.hyperspectral) as hyperspectral:
        if hyperspectral.count != 72:
            raise ValueError(
                f"expected 72 hyperspectral bands, got {hyperspectral.count}"
            )
        for tile_index, tile in enumerate(tiles):
            with rasterio.open(tile["segmentation_path"]) as source:
                segmentation = source.read(1)
                transform = source.transform
                crs = source.crs
                bounds = tuple(source.bounds)
                height = source.height
                width = source.width
            with rasterio.open(tile["tile_path"]) as source:
                if source.crs != crs:
                    raise ValueError(
                        f"{tile['name']}: CRS mismatch"
                    )
            feature_map = np.load(tile["feature_path"])[0].astype(np.float32)
            if feature_map.shape != (256, 64, 64):
                raise ValueError(
                    f"{tile['name']}: unexpected SAM shape "
                    f"{feature_map.shape}"
                )
            hyperspectral_tile = warp_hyperspectral_to_tile(
                hyperspectral,
                source_crs,
                bounds,
                crs,
                transform,
                height,
                width,
                args.resampling,
            )
            valid_hsi = np.any(hyperspectral_tile != 0, axis=0)
            mask_id_values = [
                int(value)
                for value in np.unique(segmentation)
                if value >= 0
            ]
            kept = 0
            skipped_no_hsi = 0
            for mask_id in mask_id_values:
                mask = segmentation == mask_id
                area = int(mask.sum())
                if area == 0:
                    continue
                pooled = pool_sam_features(feature_map, mask)
                if pooled is None:
                    continue
                sam_mean, sam_max, active_cells = pooled
                hsi_mask = mask & valid_hsi
                hsi_pixels = int(hsi_mask.sum())
                if hsi_pixels == 0:
                    skipped_no_hsi += 1
                    continue
                values = hyperspectral_tile[:, hsi_mask].T.astype(np.float32)
                sam_mean_rows.append(sam_mean)
                sam_max_rows.append(sam_max)
                hsi_mean_rows.append(values.mean(axis=0).astype(np.float32))
                hsi_std_rows.append(values.std(axis=0).astype(np.float32))
                mask_ids.append(mask_id)
                tile_indices.append(tile_index)
                mask_areas.append(area)
                active_sam_cells.append(active_cells)
                hsi_pixel_counts.append(hsi_pixels)
                sample_rows.append(
                    {
                        "tile": tile["name"],
                        "mask_id": mask_id,
                        "area_px": area,
                        "active_sam_cells": active_cells,
                        "hsi_pixels": hsi_pixels,
                    }
                )
                kept += 1
            tile_summaries[tile["name"]] = {
                "amg_masks": len(mask_id_values),
                "feature_masks": kept,
                "skipped_no_hyperspectral_pixel": skipped_no_hsi,
            }
            print(
                f"{tile['name']}: AMG={len(mask_id_values)}, "
                f"features={kept}"
            )

    sam_mean = np.stack(sam_mean_rows).astype(np.float32)
    sam_max = np.stack(sam_max_rows).astype(np.float32)
    hsi_mean = np.stack(hsi_mean_rows).astype(np.float32)
    hsi_std = np.stack(hsi_std_rows).astype(np.float32)
    sam_features = np.concatenate([sam_mean, sam_max], axis=1)
    hyperspectral_features = np.concatenate([hsi_mean, hsi_std], axis=1)
    features = np.concatenate(
        [sam_features, hyperspectral_features],
        axis=1,
    ).astype(np.float32)
    np.savez_compressed(
        out_dir / "unlabeled_mask_features.npz",
        features=features,
        sam_features=sam_features,
        hyperspectral_features=hyperspectral_features,
        mask_ids=np.asarray(mask_ids, dtype=np.int32),
        tile_indices=np.asarray(tile_indices, dtype=np.int16),
        mask_areas=np.asarray(mask_areas, dtype=np.int32),
        active_sam_cells=np.asarray(active_sam_cells, dtype=np.int32),
        hsi_pixel_counts=np.asarray(hsi_pixel_counts, dtype=np.int32),
    )
    with (out_dir / "unlabeled_masks.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "tile",
                "mask_id",
                "area_px",
                "active_sam_cells",
                "hsi_pixels",
            ],
        )
        writer.writeheader()
        writer.writerows(sample_rows)
    summary = {
        "amg_dir": str(Path(args.amg_dir).resolve()),
        "hyperspectral": str(Path(args.hyperspectral).resolve()),
        "hyperspectral_crs": str(source_crs),
        "tiles": [tile["name"] for tile in tiles],
        "tile_summaries": tile_summaries,
        "amg_masks": sum(
            item["amg_masks"] for item in tile_summaries.values()
        ),
        "feature_masks": int(len(features)),
        "feature_dim": int(features.shape[1]),
        "sam_dim": int(sam_features.shape[1]),
        "hyperspectral_dim": int(hyperspectral_features.shape[1]),
        "ground_truth_used_for_features": False,
        "ground_truth_used_for_mask_selection": False,
    }
    (out_dir / "feature_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
