#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export the updated final field2 annotation set to GeoJSON."""

import argparse
import json
from collections import Counter
from pathlib import Path

import shapefile


SOURCES = [
    (
        "field2p1",
        Path(
            r"F:\桌面\数据\final\field2p1_final(1)"
            r"\field2p1\Export_Output_4_补齐6号.shp"
        ),
        "FieldID",
    ),
    (
        "field2p2",
        Path(
            r"F:\桌面\数据\final\field2_p2(1)\field2_p2.shp"
        ),
        "Label_id",
    ),
    (
        "field2p3",
        Path(
            r"F:\桌面\数据\final\field2_p3(1)"
            r"\field2p3\Label.shp"
        ),
        "Label_ID",
    ),
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=r"workspace15_final\annotations\annotations.geojson",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    annotation_id = 0
    features = []
    source_counts = {}
    total_counts = Counter()
    skipped = []
    for source, path, category_field in SOURCES:
        reader = shapefile.Reader(str(path), encoding="utf-8")
        counts = Counter()
        for record_index in range(len(reader)):
            record = reader.record(record_index).as_dict()
            category = int(float(record[category_field]))
            try:
                geometry = reader.shape(record_index).__geo_interface__
            except Exception as error:
                skipped.append(
                    {
                        "source": source,
                        "source_record": record_index,
                        "reason": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            if not geometry.get("coordinates"):
                skipped.append(
                    {
                        "source": source,
                        "source_record": record_index,
                        "reason": "empty_geometry",
                    }
                )
                continue
            features.append(
                {
                    "type": "Feature",
                    "id": annotation_id,
                    "properties": {
                        "annotation_id": annotation_id,
                        "source": source,
                        "source_record": record_index,
                        "category": category,
                        "source_category_field": category_field,
                    },
                    "geometry": geometry,
                }
            )
            annotation_id += 1
            counts[category] += 1
            total_counts[category] += 1
        source_counts[source] = {
            "path": str(path),
            "category_field": category_field,
            "category_counts": dict(sorted(counts.items())),
        }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": features,
                "sources": source_counts,
                "category_counts": dict(sorted(total_counts.items())),
                "skipped": skipped,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "features": len(features),
                "sources": source_counts,
                "category_counts": dict(sorted(total_counts.items())),
                "skipped": skipped,
                "output": str(output.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
