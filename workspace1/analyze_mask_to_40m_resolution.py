#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Quantify 10m SAM masks mapped onto the coarser hyperspectral grid."""

import argparse
import csv
import json
import os
from collections import Counter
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
from rasterio.warp import transform as transform_coordinates


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace23_all_labels_90_10\segmentation",
    )
    parser.add_argument(
        "--dataset",
        default=(
            r"workspace23_all_labels_90_10"
            r"\train_dataset\mask_features.npz"
        ),
    )
    parser.add_argument(
        "--summary",
        default=(
            r"workspace23_all_labels_90_10"
            r"\train_dataset\dataset_summary.json"
        ),
    )
    parser.add_argument(
        "--hyperspectral",
        default=r"F:\桌面\数据\源数据\band72_38m.tif",
    )
    parser.add_argument("--hyperspectral-crs", default="EPSG:4547")
    parser.add_argument(
        "--out-dir",
        default=r"workspace25_resolution_analysis",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(
        Path(args.summary).read_text(encoding="utf-8")
    )
    tile_names = summary["tiles"]
    data = np.load(args.dataset)
    data_tile_indices = data["tile_indices"].astype(np.int64)
    data_mask_ids = data["mask_ids"].astype(np.int64)
    data_labels = data["labels"].astype(np.int64)
    data_coverage = data["coverage"].astype(np.float32)
    label_map = {
        (tile_names[int(tile_index)], int(mask_id)): {
            "category": int(category),
            "coverage": float(coverage),
        }
        for mask_id, tile_index, category, coverage in zip(
            data_mask_ids.tolist(),
            data_tile_indices.tolist(),
            data_labels.tolist(),
            data_coverage.tolist(),
        )
    }

    segmentation_dir = Path(args.segmentation_dir)
    segmentation_paths = sorted(
        segmentation_dir.glob("*_segmentation.tif")
    )
    source_crs = CRS.from_user_input(args.hyperspectral_crs)
    rows = []
    with rasterio.open(args.hyperspectral) as hsi_source:
        inverse_transform = ~hsi_source.transform
        hsi_width = hsi_source.width
        hsi_height = hsi_source.height
        hsi_pixel_area = abs(
            hsi_source.transform.a * hsi_source.transform.e
        )
        for segmentation_path in segmentation_paths:
            tile_name = segmentation_path.name[
                : -len("_segmentation.tif")
            ]
            with rasterio.open(segmentation_path) as source:
                segmentation = source.read(1)
                tile_transform = source.transform
                tile_crs = source.crs
                tile_pixel_area = abs(
                    source.transform.a * source.transform.e
                )
            ys, xs = np.nonzero(segmentation >= 0)
            mask_values = segmentation[ys, xs]
            x_coords, y_coords = rasterio.transform.xy(
                tile_transform,
                ys,
                xs,
                offset="center",
            )
            hsi_x, hsi_y = transform_coordinates(
                tile_crs,
                source_crs,
                x_coords,
                y_coords,
            )
            cols, hsi_rows = inverse_transform * (
                np.asarray(hsi_x),
                np.asarray(hsi_y),
            )
            cols = np.floor(cols).astype(np.int64)
            hsi_rows = np.floor(hsi_rows).astype(np.int64)
            inside = (
                (cols >= 0)
                & (cols < hsi_width)
                & (hsi_rows >= 0)
                & (hsi_rows < hsi_height)
            )
            cell_ids = np.where(
                inside,
                hsi_rows * hsi_width + cols,
                -1,
            )

            order = np.argsort(mask_values)
            sorted_masks = mask_values[order]
            sorted_cells = cell_ids[order]
            unique_masks, starts = np.unique(
                sorted_masks,
                return_index=True,
            )
            ends = np.r_[starts[1:], len(sorted_masks)]
            mask_cells = {}
            mask_areas = {}
            for mask_id, start, end in zip(
                unique_masks.tolist(),
                starts.tolist(),
                ends.tolist(),
            ):
                mask_area = end - start
                cells = sorted_cells[start:end]
                cells = np.unique(cells[cells >= 0])
                mask_cells[int(mask_id)] = cells
                mask_areas[int(mask_id)] = int(mask_area)

            association_cells = np.concatenate(
                [
                    cells
                    for cells in mask_cells.values()
                    if len(cells)
                ]
            )
            cell_counts = Counter(
                int(value) for value in association_cells.tolist()
            )
            for mask_id, cells in mask_cells.items():
                metadata = label_map.get((tile_name, mask_id))
                unique_cells = sum(
                    1
                    for cell in cells.tolist()
                    if cell_counts[int(cell)] == 1
                )
                rows.append(
                    {
                        "tile": tile_name,
                        "mask_id": int(mask_id),
                        "area_10m_pixels": int(mask_areas[mask_id]),
                        "area_m2": float(
                            mask_areas[mask_id] * tile_pixel_area
                        ),
                        "hyperspectral_cells": int(len(cells)),
                        "unique_hyperspectral_cells": int(unique_cells),
                        "equivalent_hsi_pixels": float(
                            mask_areas[mask_id]
                            * tile_pixel_area
                            / hsi_pixel_area
                        ),
                        "category": (
                            None if metadata is None
                            else metadata["category"]
                        ),
                        "label_coverage": (
                            None if metadata is None
                            else metadata["coverage"]
                        ),
                        "labeled": metadata is not None,
                    }
                )
            print(
                f"{tile_name}: masks={len(mask_cells)}, "
                f"hsi_cells={len(cell_counts)}"
            )

    area = np.asarray(
        [row["area_m2"] for row in rows],
        dtype=np.float64,
    )
    equivalent = np.asarray(
        [row["equivalent_hsi_pixels"] for row in rows],
        dtype=np.float64,
    )
    hsi_cells = np.asarray(
        [row["hyperspectral_cells"] for row in rows],
        dtype=np.int64,
    )
    unique_cells = np.asarray(
        [row["unique_hyperspectral_cells"] for row in rows],
        dtype=np.int64,
    )
    labeled = np.asarray([row["labeled"] for row in rows], dtype=bool)
    categories = np.asarray(
        [
            -1 if row["category"] is None else row["category"]
            for row in rows
        ],
        dtype=np.int64,
    )

    with (out_dir / "mask_hsi_overlap.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def metric_block(mask):
        selected = equivalent[mask]
        return {
            "masks": int(mask.sum()),
            "median_mask_area_m2": float(np.median(area[mask])),
            "median_equivalent_hsi_pixels": float(
                np.median(selected)
            ),
            "below_0_5_hsi_pixel": int((selected < 0.5).sum()),
            "below_1_hsi_pixel": int((selected < 1.0).sum()),
            "exactly_1_hsi_cell": int((hsi_cells[mask] == 1).sum()),
            "no_unique_hsi_cell": int((unique_cells[mask] == 0).sum()),
            "share_no_unique_pct": float(
                100.0
                * (unique_cells[mask] == 0).sum()
                / max(mask.sum(), 1)
            ),
        }

    details = {
        "hyperspectral_resolution_metres": [46.47828767261, 43.91005548262844],
        "hyperspectral_pixel_area_m2": float(hsi_pixel_area),
        "all_masks": metric_block(np.ones(len(rows), dtype=bool)),
        "labeled_masks": metric_block(labeled),
        "class_1": metric_block(labeled & (categories == 1)),
        "class_3": metric_block(labeled & (categories == 3)),
        "class_other": metric_block(
            labeled & ~np.isin(categories, [1, 3])
        ),
        "total_masks": int(len(rows)),
    }
    (out_dir / "resolution_impact.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
