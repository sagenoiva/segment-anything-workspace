#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build vector databases and classify field2 with 5-nearest neighbors."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SPLIT_FILE = Path(
    r"workspace7\field2\tileclip_80_20\split_assignments.csv"
)


def save_confusion_matrix(confusion, class_values, path):
    size = 900
    margin = 120
    cell = (size - margin) // len(class_values)
    canvas = Image.new("RGB", (size + 40, size + 80), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(
        str(Path(r"C:\Windows\Fonts\segoeui.ttf")),
        15,
    )
    maximum = max(1, int(confusion.max()))
    for row in range(len(class_values)):
        for col in range(len(class_values)):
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
                    (x0 + cell // 3, y0 + cell // 3),
                    str(value),
                    font=font,
                    fill=(20, 20, 20),
                )
    for index, class_value in enumerate(class_values):
        x = margin + index * cell + cell // 3
        y = margin + index * cell + cell // 3
        draw.text((x, 60), f"c{class_value}", font=font, fill=(20, 20, 20))
        draw.text((18, y), f"c{class_value}", font=font, fill=(20, 20, 20))
    draw.text((margin, 20), "predicted", font=font, fill=(20, 20, 20))
    draw.text((18, 40), "true", font=font, fill=(20, 20, 20))
    canvas.save(path)
OUT_ROOT = Path(r"workspace9_多光谱mlp\knn_vector_db")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    return parser.parse_args()


def load_mode(mode):
    if mode == "sam":
        data = np.load(r"workspace1\field2_tileclip\mask_features.npz")
        features = np.concatenate(
            [
                data["features_mean"].astype(np.float32),
                data["features_max"].astype(np.float32),
            ],
            axis=1,
        )
        group_ids = data["group_ids"].astype(np.int64)
        categories = data["labels"].astype(np.int64)
    elif mode == "spectral":
        data = np.load(r"workspace1\field2_spectral\spectral_features.npz")
        features = np.concatenate(
            [
                data["features_mean"].astype(np.float32),
                data["features_std"].astype(np.float32),
            ],
            axis=1,
        )
        group_ids = data["group_ids"].astype(np.int64)
        categories = data["labels"].astype(np.int64)
    else:
        data = np.load(r"workspace1\field2_combined\combined_features.npz")
        features = data["features"].astype(np.float32)
        group_ids = data["group_ids"].astype(np.int64)
        categories = data["labels"].astype(np.int64)
    return features, group_ids, categories


def multiclass_metrics(labels, predictions, class_values):
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    y_true = np.asarray(
        [class_to_index[int(value)] for value in labels],
        dtype=np.int64,
    )
    y_pred = np.asarray(
        [class_to_index[int(value)] for value in predictions],
        dtype=np.int64,
    )
    confusion = np.zeros((len(class_values), len(class_values)), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        confusion[truth, prediction] += 1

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
            "support": support,
        }
        if support:
            recalls.append(recall)
            f1_scores.append(f1)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def knn_predict(train_features, train_labels, test_features, k):
    train_sq = np.sum(train_features * train_features, axis=1)
    predictions = []
    neighbor_indices = []
    neighbor_distances = []
    chunk_size = 128
    for start in range(0, len(test_features), chunk_size):
        chunk = test_features[start:start + chunk_size]
        chunk_sq = np.sum(chunk * chunk, axis=1)
        distances_sq = (
            chunk_sq[:, None]
            + train_sq[None, :]
            - 2.0 * chunk @ train_features.T
        )
        distances_sq = np.maximum(distances_sq, 0)
        indices = np.argpartition(distances_sq, k - 1, axis=1)[:, :k]
        chunk_predictions = []
        chunk_neighbors = []
        chunk_neighbor_distances = []
        for row in range(len(chunk)):
            candidate_distances = distances_sq[row, indices[row]]
            order = np.argsort(candidate_distances)
            neighbors = indices[row, order]
            distances = np.sqrt(candidate_distances[order])
            labels = train_labels[neighbors]
            counts = Counter(labels.tolist())
            highest = max(counts.values())
            tied = {
                int(label)
                for label, count in counts.items()
                if count == highest
            }
            if len(tied) == 1:
                predicted = next(iter(tied))
            else:
                best_distance = {}
                for label, distance in zip(labels.tolist(), distances.tolist()):
                    if label in tied:
                        best_distance[label] = min(
                            best_distance.get(label, float("inf")),
                            float(distance),
                        )
                predicted = min(best_distance, key=best_distance.get)
            chunk_predictions.append(int(predicted))
            chunk_neighbors.append(neighbors.tolist())
            chunk_neighbor_distances.append(distances.tolist())
        predictions.extend(chunk_predictions)
        neighbor_indices.extend(chunk_neighbors)
        neighbor_distances.extend(chunk_neighbor_distances)
    return predictions, neighbor_indices, neighbor_distances


def main():
    args = parse_args()
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    split_rows = list(
        csv.DictReader(open(SPLIT_FILE, encoding="utf-8"))
    )
    train_groups = {
        int(row["annotation_id"])
        for row in split_rows
        if row["split"] == "train"
    }
    validation_groups = {
        int(row["annotation_id"])
        for row in split_rows
        if row["split"] == "validation"
    }

    summaries = {}
    for mode in ["sam", "spectral", "combined"]:
        features, group_ids, categories = load_mode(mode)
        class_values = sorted(np.unique(categories).tolist())
        train_mask = np.asarray(
            [int(group) in train_groups for group in group_ids],
            dtype=bool,
        )
        validation_mask = np.asarray(
            [int(group) in validation_groups for group in group_ids],
            dtype=bool,
        )
        if np.any(train_mask & validation_mask):
            raise ValueError(f"{mode}: train/validation overlap")

        x_train = features[train_mask]
        x_validation = features[validation_mask]
        y_train = categories[train_mask]
        y_validation = categories[validation_mask]
        mean = x_train.mean(axis=0)
        scale = x_train.std(axis=0)
        scale = np.where(scale < 1e-6, 1.0, scale)
        x_train = ((x_train - mean) / scale).astype(np.float32)
        x_validation = ((x_validation - mean) / scale).astype(np.float32)
        if mode == "combined":
            sam_weight = np.sqrt(144.0 / 512.0)
            x_train[:, :512] *= sam_weight
            x_validation[:, :512] *= sam_weight

        predictions, neighbors, distances = knn_predict(
            x_train,
            y_train,
            x_validation,
            args.k,
        )
        metrics = multiclass_metrics(
            y_validation,
            predictions,
            class_values,
        )

        out_dir = OUT_ROOT / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "vector_db.npz",
            features=x_train,
            labels=y_train,
            group_ids=group_ids[train_mask],
            class_values=np.asarray(class_values, dtype=np.int16),
            scaler_mean=mean,
            scaler_scale=scale,
            k=np.asarray([args.k], dtype=np.int16),
        )

        with (out_dir / "neighbor_details.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "sample_index",
                    "annotation_id",
                    "true_category",
                    "predicted_category",
                    "neighbor_groups",
                    "neighbor_categories",
                    "neighbor_distances",
                ]
            )
            validation_indices = np.where(validation_mask)[0]
            train_group_values = group_ids[train_mask]
            for index, predicted, neighbor_ids, distance in zip(
                validation_indices,
                predictions,
                neighbors,
                distances,
            ):
                writer.writerow(
                    [
                        int(index),
                        int(group_ids[index]),
                        int(categories[index]),
                        int(predicted),
                        "|".join(str(int(x)) for x in train_group_values[neighbor_ids]),
                        "|".join(str(int(x)) for x in y_train[neighbor_ids]),
                        "|".join(f"{float(x):.6f}" for x in distance),
                    ]
                )

        report = {
            "mode": mode,
            "k": args.k,
            "train_samples": int(train_mask.sum()),
            "validation_samples": int(validation_mask.sum()),
            "feature_dim": int(features.shape[1]),
            "distance_weighting": (
                "SAM block scaled by sqrt(144/512)"
                if mode == "combined" else "none"
            ),
            "train_objects": int(len(train_groups)),
            "validation_objects": int(len(validation_groups)),
            "class_values": class_values,
            "metrics": metrics,
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        save_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]),
            class_values,
            out_dir / "validation_confusion_matrix.png",
        )
        summaries[mode] = report
        print(
            f"{mode}: train={train_mask.sum()}, validation={validation_mask.sum()}, "
            f"acc={metrics['accuracy']:.4f}, "
            f"balanced_acc={metrics['balanced_accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}"
        )

    (OUT_ROOT / "comparison_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    labels = ["SAM", "高光谱", "SAM + 高光谱"]
    keys = ["sam", "spectral", "combined"]
    metrics = ["accuracy", "balanced_accuracy", "macro_f1"]
    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(11, 6))
    for index, metric in enumerate(metrics):
        values = [summaries[key]["metrics"][metric] for key in keys]
        ax.bar(
            x + (index - 1) * width,
            values,
            width,
            label=metric,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("5-NN vector retrieval performance")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "knn_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Saved: {OUT_ROOT}")


if __name__ == "__main__":
    main()
