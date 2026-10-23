#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate all object predictions at the common 10 m pixel grid."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import rasterize
from rasterio.windows import from_bounds


ANNOTATIONS = Path(r"workspace1\field2\annotations.geojson")
BAND4 = Path(r"output\band4_10m\tile_r007_c005.tif")
OBJECT_DATA = Path(r"workspace1\field2\mask_features.npz")
TILECLIP_DATA = Path(r"workspace1\field2_tileclip\mask_features.npz")
OUT_DIR = Path(r"workspace9_多光谱mlp\pixel_accuracy")


EXPERIMENTS = [
    (
        "对象MLP_80_20",
        Path(r"workspace7\field2\validation_predictions.csv"),
        "object_validation",
    ),
    (
        "瓦片MLP_80_20",
        Path(r"workspace7\field2\tileclip_80_20\predictions.csv"),
        "tileclip",
    ),
    (
        "SAM_MLP_20_80",
        Path(r"workspace7\field2\train20_predict80\predictions.csv"),
        "tileclip",
    ),
    (
        "高光谱_MLP_20_80",
        Path(r"workspace9_多光谱mlp\predictions.csv"),
        "object",
    ),
    (
        "联合_MLP_20_80",
        Path(r"workspace9_多光谱mlp\combined_20_80\predictions.csv"),
        "object",
    ),
    (
        "SAM_MLP_80_20",
        Path(r"workspace9_多光谱mlp\train80_predict20\sam\predictions.csv"),
        "tileclip",
    ),
    (
        "高光谱_MLP_80_20",
        Path(r"workspace9_多光谱mlp\train80_predict20\spectral\predictions.csv"),
        "object",
    ),
    (
        "联合_MLP_80_20",
        Path(r"workspace9_多光谱mlp\combined_80_20\predictions.csv"),
        "object",
    ),
    (
        "SAM_固定20",
        Path(r"workspace7\field2\fixed20_per_class_sam\predictions.csv"),
        "tileclip",
    ),
    (
        "高光谱_固定20",
        Path(r"workspace9_多光谱mlp\fixed20_per_class\predictions.csv"),
        "object",
    ),
    (
        "SAM_5NN_80_20",
        Path(r"workspace9_多光谱mlp\knn_vector_db\sam\neighbor_details.csv"),
        "tileclip",
    ),
    (
        "高光谱_5NN_80_20",
        Path(
            r"workspace9_多光谱mlp\knn_vector_db"
            r"\spectral\neighbor_details.csv"
        ),
        "object",
    ),
    (
        "联合_5NN_80_20",
        Path(
            r"workspace9_多光谱mlp\knn_vector_db"
            r"\combined\neighbor_details.csv"
        ),
        "object",
    ),
    (
        "SAM_5NN_20_80",
        Path(
            r"workspace9_多光谱mlp\knn_vector_db_20_80"
            r"\sam\neighbor_details.csv"
        ),
        "tileclip",
    ),
    (
        "高光谱_5NN_20_80",
        Path(
            r"workspace9_多光谱mlp\knn_vector_db_20_80"
            r"\spectral\neighbor_details.csv"
        ),
        "object",
    ),
    (
        "联合_5NN_20_80",
        Path(
            r"workspace9_多光谱mlp\knn_vector_db_20_80"
            r"\combined\neighbor_details.csv"
        ),
        "object",
    ),
]


def geometry_bounds(geometry):
    xs = []
    ys = []

    def visit(value):
        if isinstance(value, (list, tuple)):
            if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
                xs.append(float(value[0]))
                ys.append(float(value[1]))
            else:
                for item in value:
                    visit(item)

    visit(geometry["coordinates"])
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def save_confusion_matrix(confusion, class_values, path):
    size = 900
    margin = 120
    count = len(class_values)
    cell = (size - margin) // count
    canvas = Image.new("RGB", (size + 40, size + 80), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(
        str(Path(r"C:\Windows\Fonts\segoeui.ttf")),
        14,
    )
    maximum = max(1, int(confusion.max()))
    for row in range(count):
        for col in range(count):
            value = int(confusion[row, col])
            intensity = int(245 - 190 * value / maximum)
            x0 = margin + col * cell
            y0 = margin + row * cell
            draw.rectangle(
                (x0, y0, x0 + cell - 1, y0 + cell - 1),
                fill=(intensity, intensity, 255),
                outline=(210, 210, 210),
            )
            if value:
                draw.text(
                    (x0 + max(2, cell // 3), y0 + cell // 2),
                    str(value),
                    font=font,
                    fill=(20, 20, 20),
                )
    for index, class_value in enumerate(class_values):
        x = margin + index * cell + cell // 3
        y = margin + index * cell + cell // 2
        draw.text((x, 60), f"c{class_value}", font=font, fill=(20, 20, 20))
        draw.text((18, y), f"c{class_value}", font=font, fill=(20, 20, 20))
    draw.text((margin, 20), "predicted", font=font, fill=(20, 20, 20))
    draw.text((18, 40), "true", font=font, fill=(20, 20, 20))
    canvas.save(path)


def pixel_metrics(gt, prediction, class_values, valid_mask):
    pairs = np.stack([gt[valid_mask], prediction[valid_mask]], axis=1)
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    confusion = np.zeros((len(class_values), len(class_values)), dtype=np.int64)
    for truth, predicted in pairs:
        confusion[class_to_index[int(truth)], class_to_index[int(predicted)]] += 1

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
            "support_pixels": support,
        }
        if support > 0:
            recalls.append(recall)
            f1_scores.append(f1)
    correct = int(np.trace(confusion))
    total = int(confusion.sum())
    return {
        "pixel_accuracy": correct / max(total, 1),
        "pixel_balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "pixel_macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "evaluated_pixels": total,
        "correct_pixels": correct,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }, confusion


def load_object_predictions(experiment_name, path, kind, annotations_index):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if kind == "object_validation":
        data = np.load(OBJECT_DATA)
        sample_to_group = {
            index: int(group)
            for index, group in enumerate(data["annotation_ids"])
        }
        weighted = defaultdict(Counter)
        for index, row in enumerate(rows):
            sample_index = int(row["sample_index"])
            group = sample_to_group[sample_index]
            weighted[group][int(row["predicted_category"])] += 1
    elif kind == "tileclip":
        data = np.load(TILECLIP_DATA)
        mask_pixels = data["mask_pixels"]
        weighted = defaultdict(Counter)
        for row in rows:
            if row.get("split") not in (None, "", "validation"):
                continue
            sample_index = int(row["sample_index"])
            group = int(row["annotation_id"])
            weighted[group][int(row["predicted_category"])] += int(
                mask_pixels[sample_index]
            )
    else:
        weighted = defaultdict(Counter)
        for row in rows:
            if row.get("split") not in (None, "", "validation"):
                continue
            group = int(row["annotation_id"])
            weighted[group][int(row["predicted_category"])] += 1

    predictions = {}
    for group, counter in weighted.items():
        predictions[group] = max(
            counter,
            key=lambda value: (
                counter[value],
                -min(
                    index
                    for index, row in enumerate(rows)
                    if int(float(row.get("annotation_id", -1))) == group
                )
                if any(int(float(row.get("annotation_id", -1))) == group for row in rows)
                else 0,
            ),
        )
    return predictions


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
        label_by_id[annotation_id] = int(item["properties"]["category"])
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

    summary_rows = []
    per_class_rows = []
    detailed = {}
    for experiment_name, path, kind in EXPERIMENTS:
        if not path.exists():
            print(f"skip missing: {path}")
            continue
        predictions = load_object_predictions(
            experiment_name,
            path,
            kind,
            None,
        )
        pred_items = [
            (geometry_by_id[group], category)
            for group, category in predictions.items()
            if group in geometry_by_id
        ]
        prediction_map = rasterize(
            pred_items,
            out_shape=shape,
            transform=transform,
            fill=0,
            dtype=np.int16,
        )
        valid_mask = (gt_map > 0) & (prediction_map > 0)
        metrics, confusion = pixel_metrics(
            gt_map,
            prediction_map,
            class_values,
            valid_mask,
        )
        detailed[experiment_name] = metrics
        summary_rows.append(
            [
                experiment_name,
                metrics["pixel_accuracy"],
                metrics["pixel_balanced_accuracy"],
                metrics["pixel_macro_f1"],
                metrics["evaluated_pixels"],
                len(predictions),
            ]
        )
        for class_value in class_values:
            item = metrics["per_class"][str(int(class_value))]
            per_class_rows.append(
                [
                    experiment_name,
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
            OUT_DIR / "confusions" / f"{experiment_name}.png",
        )
        print(
            f"{experiment_name}: pixels={metrics['evaluated_pixels']}, "
            f"acc={metrics['pixel_accuracy']:.4f}, "
            f"balanced={metrics['pixel_balanced_accuracy']:.4f}, "
            f"macro_f1={metrics['pixel_macro_f1']:.4f}"
        )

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
                "predicted_objects",
            ]
        )
        writer.writerows(summary_rows)

    with (OUT_DIR / "pixel_per_class_metrics.csv").open(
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
                "support_pixels",
            ]
        )
        writer.writerows(per_class_rows)

    (OUT_DIR / "pixel_accuracy_details.json").write_text(
        json.dumps(detailed, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    names = [row[0] for row in summary_rows]
    accuracy = [row[1] for row in summary_rows]
    macro_f1 = [row[3] for row in summary_rows]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, max(7, 0.5 * len(names))))
    ax.barh(y - 0.2, accuracy, height=0.4, label="Pixel accuracy")
    ax.barh(y + 0.2, macro_f1, height=0.4, label="Pixel Macro-F1")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score")
    ax.set_title("Pixel-level validation accuracy across experiments")
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pixel_accuracy_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Saved: {OUT_DIR}")


if __name__ == "__main__":
    main()
