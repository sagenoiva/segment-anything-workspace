#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Merge field2p1-4 labels into one annotation pool with unique IDs."""

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            r"workspace15_final\annotations\annotations.geojson",
            r"workspace11_field2p4\annotations.geojson",
        ],
    )
    parser.add_argument(
        "--out",
        default=(
            r"workspace23_all_labels_90_10"
            r"\annotations\field2_all.geojson"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_features = []
    class_counts = {}
    source_counts = {}
    next_id = 0
    skipped = []
    for input_path in args.inputs:
        payload = json.loads(
            Path(input_path).read_text(encoding="utf-8")
        )
        for feature in payload.get("features", []):
            geometry = feature.get("geometry")
            properties = dict(feature.get("properties", {}))
            category = int(float(properties.get("category", 0) or 0))
            if geometry is None or category <= 0 or category == 255:
                skipped.append(
                    {
                        "source": properties.get("source", ""),
                        "category": category,
                    }
                )
                continue
            source = str(properties.get("source", "unknown"))
            properties["source"] = source
            properties["source_annotation_id"] = properties.get(
                "annotation_id"
            )
            properties["annotation_id"] = next_id
            properties["category"] = category
            next_id += 1
            output_features.append(
                {
                    "type": "Feature",
                    "geometry": geometry,
                    "properties": properties,
                }
            )
            class_counts[str(category)] = (
                class_counts.get(str(category), 0) + 1
            )
            source_counts[source] = source_counts.get(source, 0) + 1
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "type": "FeatureCollection",
        "features": output_features,
    }
    output.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    summary = {
        "inputs": [str(Path(value).resolve()) for value in args.inputs],
        "output": str(output.resolve()),
        "features": len(output_features),
        "class_counts": class_counts,
        "source_counts": source_counts,
        "skipped": skipped,
    }
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
