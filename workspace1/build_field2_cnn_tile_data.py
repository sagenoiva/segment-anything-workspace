#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build 64x64 SAM/HSI tensors and cell-level soft targets."""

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
from affine import Affine
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--segmentation-dir", required=True)
    parser.add_argument("--sam-feature-dir", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--hyperspectral",
        default=r"F:\桌面\数据\源数据\band72_38m.tif",
    )
    parser.add_argument("--hyperspectral-crs", default="EPSG:4547")
    parser.add_argument("--cells-per-side", type=int, default=64)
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
    return min(xs), min(ys), max(xs), max(ys)


def bounds_intersect(first, second):
    return not (
        first[2] <= second[0]
        or first[0] >= second[2]
        or first[3] <= second[1]
        or first[1] >= second[3]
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
    return Window(
        col_off=col_start,
        row_off=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )


def warp_hsi_to_cells(
    source,
    source_crs,
    bounds,
    crs,
    tile_transform,
    cells_per_side,
):
    window = source_window_for_tile(
        source,
        bounds,
        crs,
        source_crs,
    )
    source_data = source.read(window=window)
    destination = np.zeros(
        (source.count, cells_per_side, cells_per_side),
        dtype=np.float32,
    )
    pixel_scale_x = 512.0 / cells_per_side
    pixel_scale_y = 512.0 / cells_per_side
    destination_transform = tile_transform * Affine.scale(
        pixel_scale_x,
        pixel_scale_y,
    )
    reproject(
        source=source_data,
        destination=destination,
        src_transform=source.window_transform(window),
        src_crs=source_crs,
        src_nodata=0,
        dst_transform=destination_transform,
        dst_crs=crs,
        dst_nodata=0,
        resampling=Resampling.bilinear,
        num_threads=2,
    )
    return destination


def main():
    args = parse_args()
    segmentation_dir = Path(args.segmentation_dir)
    sam_feature_dir = Path(args.sam_feature_dir)
    out_dir = Path(args.out_dir)
    tile_dir = out_dir / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    annotations = json.loads(
        Path(args.annotations).read_text(encoding="utf-8")
    )["features"]
    annotation_items = []
    class_values = set()
    for item in annotations:
        geometry = item.get("geometry")
        bounds = geometry_bounds(geometry)
        if bounds is None:
            continue
        category = int(float(item["properties"]["category"]))
        if category <= 0:
            continue
        class_values.add(category)
        annotation_items.append(
            {
                "geometry": geometry,
                "category": category,
                "bounds": bounds,
            }
        )
    class_values = sorted(class_values)
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    source_crs = CRS.from_user_input(args.hyperspectral_crs)
    cells = args.cells_per_side
    tile_summaries = {}
    with rasterio.open(args.hyperspectral) as hyperspectral:
        for segmentation_path in sorted(
            segmentation_dir.glob("*_segmentation.tif")
        ):
            tile_name = segmentation_path.name[
                : -len("_segmentation.tif")
            ]
            with rasterio.open(segmentation_path) as source:
                annotation_map = rasterize(
                    [
                        (item["geometry"], item["category"])
                        for item in annotation_items
                        if bounds_intersect(
                            item["bounds"],
                            tuple(source.bounds),
                        )
                    ],
                    out_shape=(source.height, source.width),
                    transform=source.transform,
                    fill=0,
                    all_touched=False,
                    dtype=np.uint16,
                )
                transform = source.transform
                bounds = tuple(source.bounds)
                crs = source.crs
            sam_map = np.load(
                sam_feature_dir / f"{tile_name}_features.npy"
            )[0].astype(np.float32)
            if sam_map.shape != (256, cells, cells):
                raise ValueError(
                    f"{tile_name}: unexpected SAM shape {sam_map.shape}"
                )
            hsi_map = warp_hsi_to_cells(
                hyperspectral,
                source_crs,
                bounds,
                crs,
                transform,
                cells,
            )
            block_y = annotation_map.shape[0] // cells
            block_x = annotation_map.shape[1] // cells
            cell_soft = np.zeros(
                (len(class_values), cells, cells),
                dtype=np.float32,
            )
            for class_value in class_values:
                class_pixels = (
                    annotation_map == class_value
                ).reshape(
                    cells,
                    block_y,
                    cells,
                    block_x,
                ).sum(axis=(1, 3))
                cell_soft[class_to_index[class_value]] = (
                    class_pixels.astype(np.float32)
                    / float(block_y * block_x)
                )
            cell_label_pixels = cell_soft.sum(axis=0)
            valid = cell_label_pixels > 0
            cell_soft[:, valid] = (
                cell_soft[:, valid]
                / cell_label_pixels[valid][None, :]
            )
            hsi_valid = np.any(hsi_map != 0, axis=0)
            np.savez_compressed(
                tile_dir / f"{tile_name}.npz",
                sam_map=sam_map,
                hsi_map=hsi_map,
                cell_soft=cell_soft,
                valid_cells=valid,
                hsi_valid_cells=hsi_valid,
            )
            tile_summaries[tile_name] = {
                "labeled_cells": int(valid.sum()),
                "valid_hsi_cells": int(hsi_valid.sum()),
            }
            print(
                f"{tile_name}: labeled_cells={int(valid.sum())}, "
                f"hsi_cells={int(hsi_valid.sum())}"
            )
    summary = {
        "tiles": list(tile_summaries),
        "tile_summaries": tile_summaries,
        "class_values": class_values,
        "cells_per_side": cells,
        "segmentation_dir": str(segmentation_dir.resolve()),
        "sam_feature_dir": str(sam_feature_dir.resolve()),
        "annotations": str(Path(args.annotations).resolve()),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
