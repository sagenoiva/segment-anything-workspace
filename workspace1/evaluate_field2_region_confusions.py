#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compute pixel confusion matrices for field2p1-p4 validation groups."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rasterio
from rasterio.features import rasterize

from render_field2_prediction_mosaic import load_font
from train_field2_mlp import save_confusion_matrix


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=r"workspace23_all_labels_90_10",
    )
    parser.add_argument(
        "--out-dir",
        default=(
            r"workspace23_all_labels_90_10"
            r"\validation_evaluation\regions"
        ),
    )
    parser.add_argument(
        "--segmentation-dir",
        default="",
        help="Defaults to <root>/segmentation.",
    )
    return parser.parse_args()


def geometry_bounds(geometry):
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
    return min(xs), min(ys), max(xs), max(ys)


def bounds_intersect(a, b):
    return not (
        a[2] <= b[0]
        or a[0] >= b[2]
        or a[3] <= b[1]
        or a[1] >= b[3]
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
        per_class[str(class_value)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support_pixels": support,
        }
        if support:
            recalls.append(recall)
            f1_scores.append(f1)
    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    return {
        "accuracy": correct / max(total, 1),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "evaluated_pixels": total,
        "correct_pixels": correct,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def main():
    args = parse_args()
    root = Path(args.root)
    segmentation_dir = (
        Path(args.segmentation_dir)
        if args.segmentation_dir
        else root / "segmentation"
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(
        (root / "train_dataset" / "dataset_summary.json").read_text(
            encoding="utf-8"
        )
    )
    tile_names = dataset["tiles"]
    annotation_data = json.loads(
        (root / "annotations" / "field2_all.geojson").read_text(
            encoding="utf-8"
        )
    )
    annotation_items = []
    sources = sorted(
        {
            str(feature["properties"]["source"])
            for feature in annotation_data["features"]
        }
    )
    for feature in annotation_data["features"]:
        bounds = geometry_bounds(feature["geometry"])
        annotation_items.append(
            {
                "geometry": feature["geometry"],
                "category": int(feature["properties"]["category"]),
                "source": str(feature["properties"]["source"]),
                "bounds": bounds,
            }
        )
    split_rows = list(
        csv.DictReader(
            (root / "model" / "split_assignments.csv").open(
                encoding="utf-8",
                newline="",
            )
        )
    )
    prediction_rows = list(
        csv.DictReader(
            (root / "model" / "predictions.csv").open(
                encoding="utf-8",
                newline="",
            )
        )
    )
    prediction_by_sample = {
        int(row["sample_index"]): int(row["predicted_category"])
        for row in prediction_rows
    }
    validation_by_tile = {}
    for row in split_rows:
        if row["split"] != "validation":
            continue
        sample_index = int(row["sample_index"])
        validation_by_tile.setdefault(
            int(row["tile_index"]),
            [],
        ).append(
            {
                "sample_index": sample_index,
                "mask_id": int(row["mask_id"]),
                "predicted": prediction_by_sample[sample_index],
            }
        )

    matrices = {
        source: {}
        for source in sources
    }
    for tile_index, rows in sorted(validation_by_tile.items()):
        tile_name = tile_names[tile_index]
        with rasterio.open(
            segmentation_dir
            / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            transform = source.transform
            bounds = tuple(source.bounds)
            shape = segmentation.shape
        prediction = np.zeros(shape, dtype=np.int16)
        for row in rows:
            mask = segmentation == row["mask_id"]
            prediction[mask] = row["predicted"]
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
            out_shape=shape,
            transform=transform,
            fill=0,
            all_touched=False,
            dtype=np.int16,
        )
        for source_name in sources:
            source_items = [
                item
                for item in overlapping
                if item["source"] == source_name
            ]
            if not source_items:
                continue
            source_mask = rasterize(
                [
                    (item["geometry"], 1)
                    for item in source_items
                ],
                out_shape=shape,
                transform=transform,
                fill=0,
                all_touched=False,
                dtype=np.uint8,
            ).astype(bool)
            valid = source_mask & (ground_truth > 0) & (prediction > 0)
            if not valid.any():
                continue
            truth = ground_truth[valid]
            predicted = prediction[valid]
            values = sorted(
                set(np.unique(truth).tolist())
                | set(np.unique(predicted).tolist())
            )
            index = {value: position for position, value in enumerate(values)}
            confusion = np.zeros(
                (len(values), len(values)),
                dtype=np.int64,
            )
            for truth_value, predicted_value in zip(
                truth.tolist(),
                predicted.tolist(),
            ):
                confusion[
                    index[truth_value],
                    index[predicted_value],
                ] += 1
            if source_name not in matrices:
                matrices[source_name] = {}
            if values:
                if source_name in matrices and matrices[source_name]:
                    previous_values = matrices[source_name]["values"]
                    merged_values = sorted(
                        set(previous_values) | set(values)
                    )
                    old = np.asarray(
                        matrices[source_name]["confusion"]
                    )
                    merged = np.zeros(
                        (len(merged_values), len(merged_values)),
                        dtype=np.int64,
                    )
                    for old_row, old_value in enumerate(previous_values):
                        for old_col, old_predicted in enumerate(previous_values):
                            merged[
                                merged_values.index(old_value),
                                merged_values.index(old_predicted),
                            ] += old[old_row, old_col]
                    for new_row, new_value in enumerate(values):
                        for new_col, new_predicted in enumerate(values):
                            merged[
                                merged_values.index(new_value),
                                merged_values.index(new_predicted),
                            ] += confusion[new_row, new_col]
                    matrices[source_name] = {
                        "values": merged_values,
                        "confusion": merged.tolist(),
                    }
                else:
                    matrices[source_name] = {
                        "values": values,
                        "confusion": confusion.tolist(),
                    }

    summary = {}
    matrix_images = []
    for source_name in sources:
        item = matrices.get(source_name, {})
        if not item:
            continue
        values = item["values"]
        confusion = np.asarray(item["confusion"], dtype=np.int64)
        metrics = metrics_from_confusion(confusion, values)
        path = out_dir / f"{source_name}_pixel_confusion_matrix.png"
        save_confusion_matrix(confusion, values, path)
        matrix_images.append((source_name, path))
        summary[source_name] = {
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "evaluated_pixels": metrics["evaluated_pixels"],
            "correct_pixels": metrics["correct_pixels"],
            "per_class": metrics["per_class"],
        }
    (out_dir / "region_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (out_dir / "region_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "source",
                "pixel_accuracy",
                "pixel_balanced_accuracy",
                "pixel_macro_f1",
                "evaluated_pixels",
            ]
        )
        for source_name, values in summary.items():
            writer.writerow(
                [
                    source_name,
                    values["accuracy"],
                    values["balanced_accuracy"],
                    values["macro_f1"],
                    values["evaluated_pixels"],
                ]
            )

    font = load_font(18, bold=True)
    thumbnails = []
    for source_name, path in matrix_images:
        image = Image.open(path).convert("RGB")
        image = image.resize((700, 700), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (700, 750), (248, 249, 250))
        canvas.paste(image, (0, 50))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 12), source_name, font=font, fill=(25, 31, 36))
        thumbnails.append(canvas)
    sheet = Image.new(
        "RGB",
        (1420, 1520),
        (248, 249, 250),
    )
    for index, image in enumerate(thumbnails):
        sheet.paste(
            image,
            (
                (index % 2) * 710,
                (index // 2) * 760,
            ),
        )
    sheet.save(out_dir / "four_region_confusions.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
