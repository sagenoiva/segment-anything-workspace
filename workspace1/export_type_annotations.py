#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export a polygon shapefile with a numeric type field to GeoJSON."""

import argparse
import json
from collections import Counter
from pathlib import Path

import shapefile


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shp", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--category-field", default="type")
    parser.add_argument("--source-name", default="field2p4")
    return parser.parse_args()


def main():
    args = parse_args()
    reader = shapefile.Reader(args.shp, encoding="utf-8")
    if args.category_field not in {
        field[0] for field in reader.fields[1:]
    }:
        raise ValueError(
            f"{args.category_field!r} not in {reader.fields[1:]}"
        )
    features = []
    category_counts = Counter()
    for annotation_id, item in enumerate(reader.iterShapeRecords()):
        record = item.record.as_dict()
        category = int(float(record[args.category_field]))
        category_counts[category] += 1
        features.append(
            {
                "type": "Feature",
                "id": annotation_id,
                "properties": {
                    "annotation_id": annotation_id,
                    "source": args.source_name,
                    "source_record": annotation_id,
                    "category": category,
                    "source_category_field": args.category_field,
                },
                "geometry": item.shape.__geo_interface__,
            }
        )
    payload = {
        "type": "FeatureCollection",
        "features": features,
        "source": str(Path(args.shp).resolve()),
        "category_counts": {
            str(key): int(value)
            for key, value in sorted(category_counts.items())
        },
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "features": len(features),
                "category_counts": payload["category_counts"],
                "output": str(output.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
