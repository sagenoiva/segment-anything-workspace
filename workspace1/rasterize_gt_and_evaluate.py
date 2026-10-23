#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rasterize GT labels and compare them with complete SAM-mask predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.merge import merge

from train_field2_mlp import save_confusion_matrix


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--annotations",
        default=r"workspace11_field2p4\annotations.geojson",
    )
    parser.add_argument(
        "--prediction-dir",
        default=r"workspace11_field2p4\prediction",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace11_field2p4\evaluation",
    )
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


def build_confusion(truth, predicted, class_values):
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    confusion = np.zeros(
        (len(class_values), len(class_values)),
        dtype=np.int64,
    )
    for truth_value, predicted_value in zip(truth.tolist(), predicted.tolist()):
        confusion[
            class_to_index[int(truth_value)],
            class_to_index[int(predicted_value)],
        ] += 1
    return confusion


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
        "accuracy": float(correct / max(total, 1)),
        "balanced_accuracy": (
            float(np.mean(recalls)) if recalls else 0.0
        ),
        "macro_f1": (
            float(np.mean(f1_scores)) if f1_scores else 0.0
        ),
        "evaluated_pixels": total,
        "correct_pixels": correct,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def write_metrics(out_dir, prefix, metrics, class_values):
    with (out_dir / f"{prefix}_summary.csv").open(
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
            ]
        )
        writer.writerow(
            [
                metrics["accuracy"],
                metrics["balanced_accuracy"],
                metrics["macro_f1"],
                metrics["evaluated_pixels"],
                metrics["correct_pixels"],
            ]
        )
    with (out_dir / f"{prefix}_per_class.csv").open(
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
                    class_value,
                    item["precision"],
                    item["recall"],
                    item["f1"],
                    item["support_pixels"],
                ]
            )
    save_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        class_values,
        out_dir / f"{prefix}_confusion_matrix.png",
    )


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    gt_dir = out_dir / "gt_class_maps"
    gt_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = Path(args.prediction_dir)
    annotations = json.loads(
        Path(args.annotations).read_text(encoding="utf-8")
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

    prediction_paths = sorted(
        (prediction_dir / "prediction_maps").glob(
            "*_predicted_classes.tif"
        )
    )
    if not prediction_paths:
        raise ValueError("no prediction maps found")

    all_truth = []
    all_predicted = []
    tile_results = {}
    gt_paths = []
    for prediction_path in prediction_paths:
        tile_name = prediction_path.name[
            : -len("_predicted_classes.tif")
        ]
        with rasterio.open(prediction_path) as source:
            prediction = source.read(1)
            transform = source.transform
            crs = source.crs
            bounds = tuple(source.bounds)
            height = source.height
            width = source.width
            profile = source.profile.copy()
        overlapping = [
            item
            for item in annotation_items
            if bounds_intersect(item["bounds"], bounds)
        ]
        ground_truth = rasterize(
            [
                (item["geometry"], item["category"])
                for item in overlapping
            ],
            out_shape=(height, width),
            transform=transform,
            fill=0,
            all_touched=False,
            dtype=np.uint16,
        )
        profile.update(
            driver="GTiff",
            dtype="uint16",
            count=1,
            nodata=0,
            compress="deflate",
            predictor=2,
            BIGTIFF="IF_SAFER",
        )
        gt_path = gt_dir / f"{tile_name}_gt_classes.tif"
        with rasterio.open(gt_path, "w", **profile) as destination:
            destination.write(ground_truth, 1)
        gt_paths.append(gt_path)

        valid = ground_truth > 0
        truth = ground_truth[valid]
        predicted = prediction[valid]
        all_truth.append(truth)
        all_predicted.append(predicted)
        tile_results[tile_name] = {
            "gt_pixels": int(truth.size),
            "prediction_positive_pixels": int((predicted > 0).sum()),
            "correct_pixels": int((truth == predicted).sum()),
            "accuracy": float(
                (truth == predicted).mean() if truth.size else 0.0
            ),
        }
        print(
            f"{tile_name}: GT={truth.size}, "
            f"pred>0={(predicted > 0).sum()}, "
            f"acc={tile_results[tile_name]['accuracy']:.4f}"
        )

    gt_datasets = [rasterio.open(path) for path in gt_paths]
    try:
        gt_mosaic, gt_transform = merge(
            gt_datasets,
            nodata=0,
            method="max",
        )
        gt_mosaic = gt_mosaic[0].astype(np.uint16)
        profile = gt_datasets[0].profile.copy()
        profile.update(
            transform=gt_transform,
            height=gt_mosaic.shape[0],
            width=gt_mosaic.shape[1],
        )
        with rasterio.open(
            out_dir / "gt_class_mosaic.tif",
            "w",
            **profile,
        ) as destination:
            destination.write(gt_mosaic, 1)
    finally:
        for dataset in gt_datasets:
            dataset.close()

    truth = np.concatenate(all_truth)
    predicted = np.concatenate(all_predicted)

    all_class_values = sorted(
        set(np.unique(truth).tolist())
        | set(np.unique(predicted).tolist())
    )
    all_confusion = build_confusion(
        truth,
        predicted,
        all_class_values,
    )
    all_metrics = metrics_from_confusion(
        all_confusion,
        all_class_values,
    )
    write_metrics(
        out_dir,
        "all_gt",
        all_metrics,
        all_class_values,
    )

    supported = truth != 255
    supported_truth = truth[supported]
    supported_predicted = predicted[supported]
    supported_class_values = sorted(
        set(np.unique(supported_truth).tolist())
        | set(np.unique(supported_predicted).tolist())
    )
    supported_confusion = build_confusion(
        supported_truth,
        supported_predicted,
        supported_class_values,
    )
    supported_metrics = metrics_from_confusion(
        supported_confusion,
        supported_class_values,
    )
    write_metrics(
        out_dir,
        "supported_gt",
        supported_metrics,
        supported_class_values,
    )

    details = {
        "annotations": str(Path(args.annotations).resolve()),
        "prediction_dir": str(prediction_dir.resolve()),
        "tile_results": tile_results,
        "all_gt": {
            "class_values": all_class_values,
            "metrics": all_metrics,
        },
        "supported_gt_excluding_255": {
            "class_values": supported_class_values,
            "metrics": supported_metrics,
        },
        "ground_truth_mosaic": "gt_class_mosaic.tif",
        "prediction_mosaic": str(
            (prediction_dir / "predicted_class_mosaic.tif").resolve()
        ),
    }
    (out_dir / "evaluation_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "all_gt_accuracy": all_metrics["accuracy"],
                "all_gt_balanced_accuracy": all_metrics[
                    "balanced_accuracy"
                ],
                "all_gt_macro_f1": all_metrics["macro_f1"],
                "supported_gt_accuracy": supported_metrics["accuracy"],
                "supported_gt_balanced_accuracy": supported_metrics[
                    "balanced_accuracy"
                ],
                "supported_gt_macro_f1": supported_metrics["macro_f1"],
                "evaluated_pixels_all": all_metrics["evaluated_pixels"],
                "evaluated_pixels_supported": supported_metrics[
                    "evaluated_pixels"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
