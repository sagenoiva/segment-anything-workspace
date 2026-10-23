#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export three field2 shapefiles into one GeoJSON annotation collection."""

import argparse
import collections
import json
from pathlib import Path

import shapefile


SOURCES = [
    (
        "field2p1",
        Path(
            r"F:\桌面\数据\field2p1\field2p1"
            r"\Export_Output_4_补齐6号.shp"
        ),
    ),
    (
        "field2p2",
        Path(r"F:\桌面\数据\field2p2\field2p2.shp"),
    ),
    (
        "field2p3",
        Path(r"F:\桌面\数据\field2p3\field2p3\Label.shp"),
    ),
]


def normalize_field_name(value):
    return value.lower().replace("_", "")


def category_field(fields):
    for field in fields:
        if normalize_field_name(field[0]) in ("labelid", "fieldid"):
            return field[0]
    raise ValueError(f"no category field found: {[field[0] for field in fields]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=r"workspace1\field2\annotations.geojson",
    )
    args = parser.parse_args()

    output_features = []
    source_counts = {}
    total_counts = collections.Counter()
    annotation_id = 0

    for source_name, path in SOURCES:
        reader = shapefile.Reader(str(path), encoding="utf-8")
        field_name = category_field(reader.fields[1:])
        records = []
        for record_index, item in enumerate(reader.iterShapeRecords()):
            record = item.record.as_dict()
            category = int(float(record[field_name]))
            records.append(category)
            total_counts[category] += 1
            output_features.append(
                {
                    "type": "Feature",
                    "id": annotation_id,
                    "properties": {
                        "annotation_id": annotation_id,
                        "source": source_name,
                        "source_record": record_index,
                        "category": category,
                        "source_category_field": field_name,
                    },
                    "geometry": item.shape.__geo_interface__,
                }
            )
            annotation_id += 1
        source_counts[source_name] = {
            "count": len(records),
            "category_counts": dict(sorted(collections.Counter(records).items())),
            "category_field": field_name,
            "path": str(path),
        }

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": output_features,
                "sources": source_counts,
                "category_counts": dict(sorted(total_counts.items())),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved {len(output_features)} annotations: {output_path}")
    print(json.dumps(source_counts, ensure_ascii=False, indent=2))
    print("total", dict(sorted(total_counts.items())))


if __name__ == "__main__":
    main()
