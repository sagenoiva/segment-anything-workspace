#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate SHP mask predictions against GT polygons on AMG masks."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize


TILE_NAMES = [
    "tile_r008_c004",
    "tile_r008_c005",
    "tile_r008_c006",
    "tile_r007_c004",
    "tile_r007_c005",
    "tile_r007_c006",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--classification",
        default=r"workspace1\gt_mask_mlp\mask_classification.json",
    )
    return parser.parse_args()


def geometry_bounds(geometry):
    xs = []
    ys = []

    def visit(value):
        if isinstance(value, (list, tuple)):
            if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
                xs.append(value[0])
                ys.append(value[1])
            else:
                for item in value:
                    visit(item)

    visit(geometry["coordinates"])
    return min(xs), min(ys), max(xs), max(ys)


def intersects(a, b):
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def metrics_from_predictions(labels, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int64)
    confusion = np.zeros((2, 2), dtype=np.int64)
    for target, prediction in zip(labels, predictions):
        confusion[int(target), int(prediction)] += 1
    tn, fp = confusion[0]
    fn, tp = confusion[1]
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision_pos = tp / max(tp + fp, 1)
    precision_neg = tn / max(tn + fn, 1)
    recall_pos = sensitivity
    recall_neg = specificity
    f1_pos = 2 * precision_pos * recall_pos / max(precision_pos + recall_pos, 1e-9)
    f1_neg = 2 * precision_neg * recall_neg / max(precision_neg + recall_neg, 1e-9)
    return {
        "accuracy": float((predictions == labels).mean()),
        "balanced_accuracy": float(0.5 * (sensitivity + specificity)),
        "macro_f1": float((f1_pos + f1_neg) / 2),
        "confusion_matrix": confusion.tolist(),
    }


def main():
    args = parse_args()
    classification = json.loads(
        Path(args.classification).read_text(encoding="utf-8")
    )
    annotations = json.loads(
        Path(r"workspace1\gt_mask_mlp\annotations.geojson").read_text(
            encoding="utf-8"
        )
    )["features"]
    annotated = [
        (
            item["geometry"],
            int(item["properties"]["class_id"]) + 1,
            geometry_bounds(item["geometry"]),
        )
        for item in annotations
    ]

    records = []
    for tile_name in TILE_NAMES:
        with rasterio.open(
            Path(r"output_mask\band4_10m")
            / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            bounds = tuple(source.bounds)
            transform = source.transform
            height, width = segmentation.shape

        overlapping = [
            (geometry, value)
            for geometry, value, geom_bounds in annotated
            if intersects(geom_bounds, bounds)
        ]
        gt_map = rasterize(
            overlapping,
            out_shape=(height, width),
            transform=transform,
            fill=0,
            all_touched=False,
            dtype=np.uint8,
        )

        predictions = {
            int(record["mask_id"]): float(
                record["probability_farmland"]
            )
            for record in classification["tiles"][tile_name]
        }
        for mask_id, probability in predictions.items():
            mask = segmentation == mask_id
            area = int(mask.sum())
            gt_values = gt_map[mask]
            labeled = gt_values > 0
            labeled_count = int(labeled.sum())
            if labeled_count == 0:
                continue
            farmland = int((gt_values == 2).sum())
            other = int((gt_values == 1).sum())
            majority = int(farmland > other)
            purity = max(farmland, other) / labeled_count
            records.append(
                {
                    "tile": tile_name,
                    "mask_id": mask_id,
                    "label": majority,
                    "probability": probability,
                    "area": area,
                    "coverage": labeled_count / area,
                    "purity": purity,
                }
            )

    labels = np.asarray([item["label"] for item in records])
    probabilities = np.asarray([item["probability"] for item in records])
    coverage = np.asarray([item["coverage"] for item in records])
    purity = np.asarray([item["purity"] for item in records])
    areas = np.asarray([item["area"] for item in records])

    print(f"AMG masks with GT overlap: {len(records)}")
    for min_coverage, min_purity in [(0.5, 0.8), (0.8, 0.9)]:
        keep = (coverage >= min_coverage) & (purity >= min_purity)
        for threshold in [0.5, 0.7, 0.8, 0.87, 0.9, 0.95]:
            metrics = metrics_from_predictions(
                labels[keep],
                probabilities[keep],
                threshold,
            )
            print(
                f"coverage>={min_coverage:.1f} purity>={min_purity:.1f} "
                f"threshold={threshold:.2f} n={int(keep.sum())} "
                f"acc={metrics['accuracy']:.4f} "
                f"balanced_acc={metrics['balanced_accuracy']:.4f} "
                f"macro_f1={metrics['macro_f1']:.4f} "
                f"confusion={metrics['confusion_matrix']}"
            )

    keep = (coverage >= 0.5) & (purity >= 0.8)
    for threshold in np.linspace(0.5, 0.99, 50):
        predictions = probabilities[keep] >= threshold
        tp = int(np.sum(predictions & (labels[keep] == 1)))
        fp = int(np.sum(predictions & (labels[keep] == 0)))
        fn = int(np.sum((~predictions) & (labels[keep] == 1)))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        if recall >= 0.98:
            print(
                f"high_precision_threshold={threshold:.3f} "
                f"precision={precision:.4f} recall={recall:.4f} "
                f"fp={fp} fn={fn}"
            )

    print("area_stats", np.percentile(areas, [0, 25, 50, 75, 100]).tolist())
    print("purity_stats", np.percentile(purity, [0, 25, 50, 75, 100]).tolist())


if __name__ == "__main__":
    main()
