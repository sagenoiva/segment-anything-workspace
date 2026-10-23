#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export the external field3-P2/P3 shapefiles to one GeoJSON."""

import argparse
import json
from pathlib import Path

import shapefile


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--p2",
        default=(
            r"F:\桌面\数据\field3-P2"
            r"\field3-P2\New_Shapefile.shp"
        ),
    )
    parser.add_argument(
        "--p3",
        default=r"F:\桌面\数据\field3-P3\3033.shp",
    )
    parser.add_argument(
        "--out",
        default=(
            r"workspace23_all_labels_90_10"
            r"\external\annotations\field3_p2_p3.geojson"
        ),
    )
    return parser.parse_args()


def read_field_values(path, source, class_field):
    reader = shapefile.Reader(
        str(path),
        encoding="cp936",
        encodingErrors="replace",
    )
    field_names = [field[0] for field in reader.fields[1:]]
    class_index = field_names.index(class_field)
    features = []
    class_counts = {}
    skipped = 0
    for index, shape_record in enumerate(reader.iterShapeRecords()):
        value = shape_record.record[class_index]
        if value in (None, ""):
            skipped += 1
            continue
        try:
            category = int(float(value))
        except (TypeError, ValueError):
            skipped += 1
            continue
        if category <= 0 or category == 255:
            skipped += 1
            continue
        geometry = shape_record.shape.__geo_interface__
        geometry.pop("bbox", None)
        features.append(
            {
                "type": "Feature",
                "geometry": geometry,
                "properties": {
                    "annotation_id": len(features),
                    "source": source,
                    "source_record": index,
                    "source_annotation_id": index,
                    "category": category,
                    "source_category_field": class_field,
                },
            }
        )
        class_counts[str(category)] = (
            class_counts.get(str(category), 0) + 1
        )
    return features, class_counts, skipped


def main():
    args = parse_args()
    p2_features, p2_counts, p2_skipped = read_field_values(
        Path(args.p2),
        "field3_p2",
        "class_name",
    )
    p3_features, p3_counts, p3_skipped = read_field_values(
        Path(args.p3),
        "field3_p3",
        "type",
    )
    for index, feature in enumerate(p2_features + p3_features):
        feature["properties"]["annotation_id"] = index
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": p2_features + p3_features,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    summary = {
        "output": str(output.resolve()),
        "features": len(p2_features) + len(p3_features),
        "p2_features": len(p2_features),
        "p3_features": len(p3_features),
        "p2_class_counts": p2_counts,
        "p3_class_counts": p3_counts,
        "p2_skipped": p2_skipped,
        "p3_skipped": p3_skipped,
    }
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
