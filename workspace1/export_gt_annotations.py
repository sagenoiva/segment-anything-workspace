#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export gt.shp polygons and binary labels for mask-feature extraction."""

import argparse
import collections
import json
from pathlib import Path

import shapefile


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shp",
        default=r"F:\桌面\数据\gt.shp",
        help="Input annotated polygon shapefile.",
    )
    parser.add_argument(
        "--out",
        default=r"workspace1\gt_mask_mlp\annotations.geojson",
        help="Output GeoJSON with binary labels.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    reader = shapefile.Reader(args.shp, encoding="utf-8")
    features = []
    type_counts = collections.Counter()

    for annotation_id, item in enumerate(reader.iterShapeRecords()):
        record = item.record.as_dict()
        source_type = int(record["type"])
        is_farmland = source_type in (1, 3)
        type_counts[source_type] += 1
        features.append(
            {
                "type": "Feature",
                "id": annotation_id,
                "properties": {
                    "annotation_id": annotation_id,
                    "source_id": int(record["Id"]),
                    "source_type": source_type,
                    "class_id": int(is_farmland),
                    "class_name": "farmland" if is_farmland else "other",
                    "shape_area_m2": float(record["Shape_Area"]),
                },
                "geometry": item.shape.__geo_interface__,
            }
        )

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    collection = {"type": "FeatureCollection", "features": features}
    output_path.write_text(
        json.dumps(collection, ensure_ascii=False),
        encoding="utf-8",
    )

    farmland = sum(count for source_type, count in type_counts.items() if source_type in (1, 3))
    other = len(features) - farmland
    print(f"Saved {len(features)} annotations to: {output_path}")
    print(f"Source type counts: {dict(sorted(type_counts.items()))}")
    print(f"Binary counts: farmland={farmland}, other={other}")


if __name__ == "__main__":
    main()
