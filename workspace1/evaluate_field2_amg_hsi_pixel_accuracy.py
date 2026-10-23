#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate labeled SAM-mask predictions on the original SHP pixel grid."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize

from train_field2_mlp import save_confusion_matrix


DEFAULT_ROOT = r"workspace10-final\hsi_sam_masks_80_20"
DEFAULT_SEGMENTATION_DIR = r"workspace10-final"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument(
        "--segmentation-dir",
        default=DEFAULT_SEGMENTATION_DIR,
    )
    parser.add_argument("--out-dir", default=None)
    return parser.parse_args()


def geometry_bounds(geometry):
    if not geometry:
        return None
    xs = []
    ys = []

    def visit(value):
        if isinstance(value, (list, tuple)):
            if len(value) == 2 and all(
                isinstance(item, (int, float)) for item in value
            ):
                xs.append(float(value[0]))
                ys.append(float(value[1]))
            else:
                for item in value:
                    visit(item)

    visit(geometry.get("coordinates", []))
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def bounds_intersect(first, second):
    return not (
        first[2] <= second[0]
        or first[0] >= second[2]
        or first[3] <= second[1]
        or first[1] >= second[3]
    )


def metrics_from_confusion(confusion, class_values):
    per_class = {}
    recalls = []
    f1_scores = []
    for index, class_value in enumerate(class_values):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum() - tp)
        fn = int(confusion[index, :].sum() - tp)
        support = int(confusion[index, :].sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        per_class[str(int(class_value))] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support_pixels": support,
        }
        if support:
            recalls.append(recall)
            f1_scores.append(f1)
    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    return {
        "pixel_accuracy": float(correct / max(total, 1)),
        "pixel_balanced_accuracy": (
            float(np.mean(recalls)) if recalls else 0.0
        ),
        "pixel_macro_f1": (
            float(np.mean(f1_scores)) if f1_scores else 0.0
        ),
        "evaluated_pixels": total,
        "correct_pixels": correct,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def main():
    args = parse_args()
    root = Path(args.root)
    segmentation_dir = Path(args.segmentation_dir)
    out_dir = Path(args.out_dir) if args.out_dir else root / "pixel_accuracy"
    prediction_dir = out_dir / "validation_prediction_maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)

    summary_data = json.loads(
        (root / "dataset_summary.json").read_text(encoding="utf-8")
    )
    tile_names = summary_data["tiles"]
    annotations = json.loads(
        (root / "annotations.geojson").read_text(encoding="utf-8")
    )["features"]
    annotation_items = []
    for item in annotations:
        bounds = geometry_bounds(item.get("geometry"))
        if bounds is None:
            continue
        annotation_items.append(
            {
                "geometry": item["geometry"],
                "category": int(float(item["properties"]["category"])),
                "bounds": bounds,
            }
        )

    split_by_sample = {
        int(row["sample_index"]): row
        for row in csv.DictReader(
            (root / "split_assignments.csv").open(encoding="utf-8")
        )
    }
    predictions_by_sample = {
        int(row["sample_index"]): int(row["predicted_category"])
        for row in csv.DictReader(
            (root / "predictions.csv").open(encoding="utf-8")
        )
        if row["split"] == "validation"
    }

    rows_by_tile = defaultdict(list)
    for sample_index, predicted_category in predictions_by_sample.items():
        split_row = split_by_sample[sample_index]
        if split_row["split"] != "validation":
            raise ValueError(
                f"sample {sample_index}: prediction/split mismatch"
            )
        rows_by_tile[int(split_row["tile_index"])].append(
            {
                "sample_index": sample_index,
                "mask_id": int(split_row["mask_id"]),
                "category": int(split_row["category"]),
                "predicted_category": predicted_category,
            }
        )

    ground_truth_values = []
    predicted_values = []
    tile_results = {}
    missing_mask_rows = []
    for tile_index in sorted(rows_by_tile):
        tile_name = tile_names[tile_index]
        segmentation_path = (
            segmentation_dir / f"{tile_name}_segmentation.tif"
        )
        with rasterio.open(segmentation_path) as source:
            segmentation = source.read(1)
            transform = source.transform
            bounds = tuple(source.bounds)
            profile = source.profile.copy()
            height = source.height
            width = source.width

        overlapping_annotations = [
            item
            for item in annotation_items
            if bounds_intersect(item["bounds"], bounds)
        ]
        ground_truth = rasterize(
            [
                (item["geometry"], item["category"])
                for item in overlapping_annotations
            ],
            out_shape=(height, width),
            transform=transform,
            fill=0,
            all_touched=False,
            dtype=np.int16,
        )
        prediction_map = np.zeros((height, width), dtype=np.int16)
        tile_validation_pixels = 0
        tile_correct_pixels = 0
        matched_masks = 0
        for row in rows_by_tile[tile_index]:
            mask = segmentation == row["mask_id"]
            mask_pixels = int(mask.sum())
            if mask_pixels == 0:
                missing_mask_rows.append(
                    {
                        "tile": tile_name,
                        "mask_id": row["mask_id"],
                        "sample_index": row["sample_index"],
                    }
                )
                continue
            prediction_map[mask] = row["predicted_category"]
            matched_masks += 1

        valid = (ground_truth > 0) & (prediction_map > 0)
        truth = ground_truth[valid]
        predicted = prediction_map[valid]
        ground_truth_values.append(truth)
        predicted_values.append(predicted)
        tile_validation_pixels = int(truth.size)
        tile_correct_pixels = int((truth == predicted).sum())

        profile.update(
            driver="GTiff",
            dtype="int16",
            count=1,
            nodata=0,
            compress="deflate",
        )
        prediction_path = (
            prediction_dir / f"{tile_name}_validation_prediction.tif"
        )
        with rasterio.open(prediction_path, "w", **profile) as destination:
            destination.write(prediction_map, 1)

        tile_results[tile_name] = {
            "validation_masks": len(rows_by_tile[tile_index]),
            "matched_masks": matched_masks,
            "evaluated_pixels": tile_validation_pixels,
            "correct_pixels": tile_correct_pixels,
            "pixel_accuracy": (
                tile_correct_pixels / max(tile_validation_pixels, 1)
            ),
            "prediction_map": str(prediction_path.relative_to(out_dir)),
        }
        print(
            f"{tile_name}: masks={len(rows_by_tile[tile_index])}, "
            f"pixels={tile_validation_pixels}, "
            f"acc={tile_results[tile_name]['pixel_accuracy']:.4f}"
        )

    if not ground_truth_values:
        raise ValueError("no validation pixels found")
    truth = np.concatenate(ground_truth_values)
    predicted = np.concatenate(predicted_values)
    class_values = sorted(
        set(np.unique(truth).tolist())
        | set(np.unique(predicted).tolist())
    )
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    truth_indices = np.asarray(
        [class_to_index[int(value)] for value in truth.tolist()],
        dtype=np.int64,
    )
    predicted_indices = np.asarray(
        [class_to_index[int(value)] for value in predicted.tolist()],
        dtype=np.int64,
    )
    flat_indices = (
        truth_indices * len(class_values) + predicted_indices
    )
    confusion = np.bincount(
        flat_indices,
        minlength=len(class_values) ** 2,
    ).reshape(len(class_values), len(class_values))
    metrics = metrics_from_confusion(confusion, class_values)

    mask_metrics = json.loads(
        (root / "metrics.json").read_text(encoding="utf-8")
    )["validation_metrics"]
    details = {
        "evaluation": (
            "Validation SAM masks are painted with their predicted "
            "category, then compared with the original SHP category "
            "raster only on pixels that are both validated and labeled."
        ),
        "root": str(root.resolve()),
        "segmentation_dir": str(segmentation_dir.resolve()),
        "validation_masks": int(len(predictions_by_sample)),
        "class_values": class_values,
        "pixel_metrics": metrics,
        "mask_metrics": mask_metrics,
        "tile_results": tile_results,
        "missing_masks": missing_mask_rows,
    }
    (out_dir / "pixel_accuracy_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (out_dir / "pixel_accuracy_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "pixel_accuracy",
                "pixel_balanced_accuracy",
                "pixel_macro_f1",
                "evaluated_pixels",
                "correct_pixels",
                "validation_masks",
                "mask_accuracy",
                "mask_balanced_accuracy",
                "mask_macro_f1",
            ]
        )
        writer.writerow(
            [
                metrics["pixel_accuracy"],
                metrics["pixel_balanced_accuracy"],
                metrics["pixel_macro_f1"],
                metrics["evaluated_pixels"],
                metrics["correct_pixels"],
                len(predictions_by_sample),
                mask_metrics["accuracy"],
                mask_metrics["balanced_accuracy"],
                mask_metrics["macro_f1"],
            ]
        )

    with (out_dir / "pixel_per_class_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "category",
                "precision",
                "recall",
                "f1",
                "support_pixels",
            ]
        )
        for class_value in class_values:
            item = metrics["per_class"][str(int(class_value))]
            writer.writerow(
                [
                    int(class_value),
                    item["precision"],
                    item["recall"],
                    item["f1"],
                    item["support_pixels"],
                ]
            )

    save_confusion_matrix(
        confusion,
        class_values,
        out_dir / "pixel_validation_confusion_matrix.png",
    )
    readme = (
        "# Pixel-level validation accuracy\n\n"
        f"- Validation SAM masks: {len(predictions_by_sample)}\n"
        f"- Evaluated labeled pixels: {metrics['evaluated_pixels']}\n"
        f"- Pixel accuracy: {metrics['pixel_accuracy']:.6f}\n"
        "- Pixel balanced accuracy: "
        f"{metrics['pixel_balanced_accuracy']:.6f}\n"
        f"- Pixel macro-F1: {metrics['pixel_macro_f1']:.6f}\n"
        f"- Mask accuracy: {mask_metrics['accuracy']:.6f}\n"
        "- Predictions are painted into each validation SAM mask and "
        "compared with the original SHP raster on labeled pixels.\n"
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    print(
        json.dumps(
            {
                "validation_masks": int(len(predictions_by_sample)),
                "evaluated_pixels": metrics["evaluated_pixels"],
                "correct_pixels": metrics["correct_pixels"],
                "pixel_accuracy": round(
                    metrics["pixel_accuracy"],
                    6,
                ),
                "pixel_balanced_accuracy": round(
                    metrics["pixel_balanced_accuracy"],
                    6,
                ),
                "pixel_macro_f1": round(
                    metrics["pixel_macro_f1"],
                    6,
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
