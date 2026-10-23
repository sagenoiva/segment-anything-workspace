#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Validate and summarize the consolidated final AMG segmentation set."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tile-dir",
        default=r"output\band4_10m",
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"output_mask\band4_10m",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    tile_dir = Path(args.tile_dir)
    segmentation_dir = Path(args.segmentation_dir)
    rows = []
    total_masks = 0
    for tile_path in sorted(tile_dir.glob("*.tif")):
        tile_name = tile_path.stem
        segmentation_path = (
            segmentation_dir / f"{tile_name}_segmentation.tif"
        )
        if not segmentation_path.exists():
            raise FileNotFoundError(segmentation_path)
        with rasterio.open(tile_path) as tile:
            tile_shape = (tile.height, tile.width)
            tile_crs = tile.crs
            tile_transform = tile.transform
        with rasterio.open(segmentation_path) as segmentation:
            values = segmentation.read(1)
            mask_ids = np.unique(values[values >= 0])
            coverage = float((values >= 0).mean())
            shape = (segmentation.height, segmentation.width)
            crs = segmentation.crs
            transform = segmentation.transform
        mask_count = int(len(mask_ids))
        total_masks += mask_count
        rows.append(
            {
                "tile": tile_name,
                "segmentation": segmentation_path.name,
                "height": shape[0],
                "width": shape[1],
                "masks": mask_count,
                "coverage": coverage,
                "shape_matches_source": shape == tile_shape,
                "crs_matches_source": crs == tile_crs,
                "transform_matches_source": transform == tile_transform,
            }
        )
    with (segmentation_dir / "segmentation_manifest.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)
    nonempty = [row for row in rows if row["masks"] > 0]
    parameters = {
        "sam_model": "vit_h",
        "checkpoint": "sam_vit_h_4b8939.pth",
        "points_per_side": 32,
        "points_per_batch": 8,
        "pred_iou_thresh": 0.7,
        "stability_score_thresh": 0.4,
        "box_nms_thresh": 0.9,
        "crop_n_layers": 2,
        "crop_n_points_downscale_factor": 2,
        "min_mask_region_area": 100,
        "deoverlap_min_retention_ratio": 0.01,
        "save_features": False,
    }
    summary = {
        "tile_count": len(rows),
        "segmentation_count": len(rows),
        "nonempty_tiles": len(nonempty),
        "empty_tiles": len(rows) - len(nonempty),
        "total_masks": total_masks,
        "mean_masks_nonempty": (
            float(np.mean([row["masks"] for row in nonempty]))
            if nonempty
            else 0.0
        ),
        "all_shapes_match": all(
            row["shape_matches_source"] for row in rows
        ),
        "all_crs_match": all(
            row["crs_matches_source"] for row in rows
        ),
        "all_transforms_match": all(
            row["transform_matches_source"] for row in rows
        ),
        "parameters": parameters,
    }
    (segmentation_dir / "final_parameters.json").write_text(
        json.dumps(parameters, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (segmentation_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
