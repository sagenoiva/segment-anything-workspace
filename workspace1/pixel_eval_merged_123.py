#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate all experiments after merging classes 1, 2, and 3."""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds

from pixel_eval_all_experiments import (
    ANNOTATIONS,
    BAND4,
    EXPERIMENTS,
    geometry_bounds,
    load_object_predictions,
    save_confusion_matrix,
)


OUT_DIR = Path(r"workspace9_多光谱mlp\pixel_accuracy_merge123")
MERGED_VALUE = 100


def merge_class(value):
    value = int(value)
    return MERGED_VALUE if value in (1, 2, 3) else value


def confusion_metrics(confusion, class_values):
    recalls = []
    f1_scores = []
    per_class = {}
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
            "support": support,
        }
        if support:
            recalls.append(recall)
            f1_scores.append(f1)
    return {
        "accuracy": float(np.trace(confusion) / max(confusion.sum(), 1)),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def build_confusion(true_values, predicted_values, class_values):
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    confusion = np.zeros((len(class_values), len(class_values)), dtype=np.int64)
    for truth, prediction in zip(true_values, predicted_values):
        confusion[
            class_to_index[int(truth)],
            class_to_index[int(prediction)],
        ] += 1
    return confusion


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "confusions").mkdir(parents=True, exist_ok=True)
    payload = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    annotations = payload["features"]
    geometry_by_id = {}
    label_by_id = {}
    bounds = None
    for item in annotations:
        geom_bounds = geometry_bounds(item["geometry"])
        if geom_bounds is None:
            continue
        annotation_id = int(item["properties"]["annotation_id"])
        geometry_by_id[annotation_id] = item["geometry"]
        label_by_id[annotation_id] = merge_class(
            item["properties"]["category"]
        )
        if bounds is None:
            bounds = list(geom_bounds)
        else:
            bounds[0] = min(bounds[0], geom_bounds[0])
            bounds[1] = min(bounds[1], geom_bounds[1])
            bounds[2] = max(bounds[2], geom_bounds[2])
            bounds[3] = max(bounds[3], geom_bounds[3])

    with rasterio.open(BAND4) as source:
        window = from_bounds(
            *bounds,
            transform=source.transform,
        ).round_offsets().round_lengths()
        transform = source.window_transform(window)
        shape = (int(window.height), int(window.width))

    class_values = sorted(set(label_by_id.values()))
    gt_map = rasterize(
        [(geometry_by_id[group], label_by_id[group]) for group in geometry_by_id],
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype=np.int16,
    )

    object_rows = []
    pixel_rows = []
    object_per_class_rows = []
    pixel_per_class_rows = []
    detailed = {}
    for experiment_name, path, kind in EXPERIMENTS:
        if not path.exists():
            continue
        raw_predictions = load_object_predictions(
            experiment_name,
            path,
            kind,
            None,
        )
        predictions = {
            group: merge_class(category)
            for group, category in raw_predictions.items()
            if group in geometry_by_id
        }

        object_true = [label_by_id[group] for group in predictions]
        object_predicted = [predictions[group] for group in predictions]
        object_confusion = build_confusion(
            object_true,
            object_predicted,
            class_values,
        )
        object_metrics = confusion_metrics(object_confusion, class_values)

        prediction_map = rasterize(
            [(geometry_by_id[group], category) for group, category in predictions.items()],
            out_shape=shape,
            transform=transform,
            fill=0,
            dtype=np.int16,
        )
        valid_mask = (gt_map > 0) & (prediction_map > 0)
        gt_values = gt_map[valid_mask].tolist()
        pred_values = prediction_map[valid_mask].tolist()
        pixel_confusion = build_confusion(gt_values, pred_values, class_values)
        pixel_metrics = confusion_metrics(pixel_confusion, class_values)

        object_rows.append(
            [
                experiment_name,
                object_metrics["accuracy"],
                object_metrics["balanced_accuracy"],
                object_metrics["macro_f1"],
                len(predictions),
            ]
        )
        pixel_rows.append(
            [
                experiment_name,
                pixel_metrics["accuracy"],
                pixel_metrics["balanced_accuracy"],
                pixel_metrics["macro_f1"],
                int(valid_mask.sum()),
            ]
        )
        for class_value in class_values:
            item = object_metrics["per_class"][str(int(class_value))]
            object_per_class_rows.append(
                [
                    experiment_name,
                    int(class_value),
                    item["precision"],
                    item["recall"],
                    item["f1"],
                    item["support"],
                ]
            )
            item = pixel_metrics["per_class"][str(int(class_value))]
            pixel_per_class_rows.append(
                [
                    experiment_name,
                    int(class_value),
                    item["precision"],
                    item["recall"],
                    item["f1"],
                    item["support"],
                ]
            )
        detailed[experiment_name] = {
            "object_metrics": object_metrics,
            "pixel_metrics": pixel_metrics,
        }
        save_confusion_matrix(
            object_confusion,
            class_values,
            OUT_DIR / "confusions" / f"{experiment_name}_object.png",
        )
        save_confusion_matrix(
            pixel_confusion,
            class_values,
            OUT_DIR / "confusions" / f"{experiment_name}_pixel.png",
        )
        print(
            f"{experiment_name}: object_acc={object_metrics['accuracy']:.4f}, "
            f"pixel_acc={pixel_metrics['accuracy']:.4f}, "
            f"pixel_bal={pixel_metrics['balanced_accuracy']:.4f}, "
            f"pixel_f1={pixel_metrics['macro_f1']:.4f}"
        )

    with (OUT_DIR / "object_accuracy_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "experiment",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "predicted_objects",
            ]
        )
        writer.writerows(object_rows)

    with (OUT_DIR / "pixel_accuracy_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "experiment",
                "pixel_accuracy",
                "pixel_balanced_accuracy",
                "pixel_macro_f1",
                "evaluated_pixels",
            ]
        )
        writer.writerows(pixel_rows)

    for filename, rows in [
        ("object_per_class_metrics.csv", object_per_class_rows),
        ("pixel_per_class_metrics.csv", pixel_per_class_rows),
    ]:
        with (OUT_DIR / filename).open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "experiment",
                    "category",
                    "precision",
                    "recall",
                    "f1",
                    "support",
                ]
            )
            writer.writerows(rows)

    (OUT_DIR / "merged_123_details.json").write_text(
        json.dumps(
            {
                "merged_classes": [1, 2, 3],
                "merged_value": MERGED_VALUE,
                "class_values": class_values,
                "experiments": detailed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    names = [row[0] for row in pixel_rows]
    object_accuracy = {row[0]: row[1] for row in object_rows}
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, max(7, 0.5 * len(names))))
    ax.barh(
        y - 0.2,
        [row[1] for row in pixel_rows],
        height=0.4,
        label="Pixel accuracy",
    )
    ax.barh(
        y + 0.2,
        [object_accuracy[name] for name in names],
        height=0.4,
        label="Object accuracy",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Accuracy")
    ax.set_title("Classes 1/2/3 merged: accuracy comparison")
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "merged_accuracy_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Saved: {OUT_DIR}")


if __name__ == "__main__":
    main()
