#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export the consolidated GT.shp to a clean 2D GeoJSON."""

import argparse
import collections
import json
from pathlib import Path

import shapefile


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shp",
        default=r"F:\桌面\数据\总\GT.shp",
    )
    parser.add_argument(
        "--out",
        default=(
            r"workspace30_total_slca_hsi_911"
            r"\annotations\annotations.geojson"
        ),
    )
    parser.add_argument("--category-field", default="type")
    parser.add_argument(
        "--exclude-categories",
        default="0,22,33,255",
    )
    return parser.parse_args()


def is_number(value):
    return isinstance(value, (int, float))


def strip_coordinate_z(value):
    if not isinstance(value, (list, tuple)):
        return value
    if (
        len(value) >= 2
        and is_number(value[0])
        and is_number(value[1])
    ):
        return [float(value[0]), float(value[1])]
    return [strip_coordinate_z(item) for item in value]


def normalize_geometry(shape):
    geometry = shape.__geo_interface__
    if not geometry or not geometry.get("coordinates"):
        raise ValueError("empty_geometry")
    geometry = dict(geometry)
    geometry["coordinates"] = strip_coordinate_z(
        geometry["coordinates"]
    )
    return geometry


def main():
    args = parse_args()
    excluded = {
        int(value)
        for value in args.exclude_categories.split(",")
        if value.strip()
    }
    reader = shapefile.Reader(args.shp, encoding="utf-8")
    features = []
    category_counts = collections.Counter()
    excluded_counts = collections.Counter()
    skipped = []
    for source_record, record in enumerate(reader.iterRecords()):
        properties = record.as_dict()
        raw_category = properties.get(args.category_field)
        try:
            category = int(float(raw_category))
        except (TypeError, ValueError):
            skipped.append(
                {
                    "source_record": source_record,
                    "reason": "invalid_category",
                    "value": raw_category,
                }
            )
            continue
        if category in excluded:
            excluded_counts[category] += 1
            continue
        try:
            geometry = normalize_geometry(reader.shape(source_record))
        except Exception as error:
            skipped.append(
                {
                    "source_record": source_record,
                    "category": category,
                    "reason": f"{type(error).__name__}: {error}",
                }
            )
            continue
        annotation_id = len(features)
        source = str(properties.get("source") or "").strip()
        features.append(
            {
                "type": "Feature",
                "id": annotation_id,
                "properties": {
                    "annotation_id": annotation_id,
                    "source_record": source_record,
                    "source": source or "total",
                    "category": category,
                    "shape_area_m2": float(
                        properties.get("Shape_Area") or 0.0
                    ),
                    "source_category_field": args.category_field,
                },
                "geometry": geometry,
            }
        )
        category_counts[category] += 1

    if not features:
        raise ValueError("no valid annotations exported")
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "type": "FeatureCollection",
        "features": features,
        "source": str(Path(args.shp).resolve()),
        "category_field": args.category_field,
        "excluded_categories": sorted(excluded),
        "category_counts": {
            str(key): int(value)
            for key, value in sorted(category_counts.items())
        },
        "excluded_counts": {
            str(key): int(value)
            for key, value in sorted(excluded_counts.items())
        },
        "skipped": skipped,
    }
    output.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    summary = {
        "input": str(Path(args.shp).resolve()),
        "output": str(output.resolve()),
        "features": len(features),
        "category_counts": payload["category_counts"],
        "excluded_counts": payload["excluded_counts"],
        "skipped": skipped,
    }
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
