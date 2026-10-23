#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert classified AMG label rasters to polygon parts JSON."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import shapes


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--classification",
        required=True,
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"output_mask\band4_10m",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
    )
    parser.add_argument("--farmland-only", action="store_true")
    return parser.parse_args()


def signed_area(ring):
    points = np.asarray(ring, dtype=np.float64)
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def orient_ring(ring, clockwise):
    ring = [list(map(float, point)) for point in ring]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    area = signed_area(ring)
    should_reverse = (clockwise and area > 0) or ((not clockwise) and area < 0)
    if should_reverse:
        ring.reverse()
    return ring


def add_geometry_parts(geometry, parts):
    geometry_type = geometry["type"]
    coordinates = geometry["coordinates"]
    if geometry_type == "Polygon":
        polygons = [coordinates]
    elif geometry_type == "MultiPolygon":
        polygons = coordinates
    else:
        return

    for polygon in polygons:
        if not polygon:
            continue
        parts.append(orient_ring(polygon[0], clockwise=True))
        for hole in polygon[1:]:
            parts.append(orient_ring(hole, clockwise=False))


def main():
    args = parse_args()
    classification = json.loads(
        Path(args.classification).read_text(encoding="utf-8")
    )
    segmentation_dir = Path(args.segmentation_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_records = 0
    total_missing = 0
    for tile_name, records in classification["tiles"].items():
        record_by_id = {
            int(record["mask_id"]): record
            for record in records
        }
        parts_by_id = {mask_id: [] for mask_id in record_by_id}

        with rasterio.open(
            segmentation_dir / f"{tile_name}_segmentation.tif"
        ) as source:
            label_map = source.read(1)
            transform = source.transform
            crs_wkt = source.crs.to_wkt()
            pixel_area = abs(transform.a * transform.e)
            for geometry, value in shapes(
                label_map,
                mask=label_map >= 0,
                transform=transform,
                connectivity=4,
            ):
                mask_id = int(value)
                if mask_id in parts_by_id:
                    add_geometry_parts(geometry, parts_by_id[mask_id])

        output_records = []
        for mask_id, record in record_by_id.items():
            if args.farmland_only and int(record["class_id"]) != 1:
                continue
            parts = parts_by_id[mask_id]
            if not parts:
                total_missing += 1
                continue
            output_records.append(
                {
                    **record,
                    "area_m2": float(record["area_px"] * pixel_area),
                    "n_parts": int(len(parts)),
                    "parts": parts,
                }
            )
        total_records += len(output_records)
        tile_output = {
            "tile": tile_name,
            "crs": crs_wkt,
            "records": output_records,
        }
        (out_dir / f"{tile_name}.json").write_text(
            json.dumps(tile_output, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"{tile_name}: polygons={len(output_records)}")

    print(f"Total polygon records: {total_records}")
    print(f"Missing polygon records: {total_missing}")


if __name__ == "__main__":
    main()
