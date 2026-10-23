#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Write one classified polygon shapefile per raster tile."""

import argparse
import json
from pathlib import Path

import shapefile


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    parts_dir = Path(args.parts_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_records = 0
    for parts_path in sorted(parts_dir.glob("*.json")):
        payload = json.loads(parts_path.read_text(encoding="utf-8"))
        tile_name = payload["tile"]
        output_base = out_dir / tile_name
        writer = shapefile.Writer(
            str(output_base),
            shapeType=shapefile.POLYGON,
            encoding="utf-8",
        )
        writer.field("tile_name", "C", 32)
        writer.field("mask_id", "N", 10, 0)
        writer.field("class_id", "N", 2, 0)
        writer.field("class_name", "C", 10)
        writer.field("prob_farm", "F", 12, 6)
        writer.field("is_farm", "N", 2, 0)
        writer.field("area_px", "N", 10, 0)
        writer.field("area_m2", "F", 20, 3)
        writer.field("n_parts", "N", 6, 0)

        for record in payload["records"]:
            writer.poly(record["parts"])
            writer.record(
                tile_name,
                int(record["mask_id"]),
                int(record["class_id"]),
                record["class_name"],
                float(record["probability_farmland"]),
                int(record["class_id"]),
                int(record["area_px"]),
                float(record["area_m2"]),
                int(record["n_parts"]),
            )
            total_records += 1
        writer.close()

        output_base.with_suffix(".prj").write_text(
            payload["crs"],
            encoding="utf-8",
        )
        output_base.with_suffix(".cpg").write_text(
            "UTF-8",
            encoding="ascii",
        )
        print(f"{tile_name}.shp: {len(payload['records'])} polygons")

    print(f"Total polygons written: {total_records}")


if __name__ == "__main__":
    main()
