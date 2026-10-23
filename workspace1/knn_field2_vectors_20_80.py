#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build 20/80 KNN vector databases with a per-class minimum."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from knn_field2_vectors import (
    knn_predict,
    load_mode,
    multiclass_metrics,
    save_confusion_matrix,
)


OUT_ROOT = Path(r"workspace9_多光谱mlp\knn_vector_db_20_80")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--db-ratio", type=float, default=0.20)
    parser.add_argument("--min-per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_database_groups(args):
    spectral = np.load(
        r"workspace1\field2_spectral\spectral_features.npz"
    )
    group_ids = spectral["group_ids"].astype(np.int64)
    categories = spectral["labels"].astype(np.int64)
    group_labels = {
        int(group): int(category)
        for group, category in zip(group_ids, categories)
    }
    by_class = defaultdict(list)
    for group, category in group_labels.items():
        by_class[category].append(group)

    rng = np.random.RandomState(args.seed)
    database_groups = set()
    database_counts = {}
    for category in sorted(by_class):
        groups = by_class[category]
        rng.shuffle(groups)
        count = len(groups)
        if count <= args.min_per_class:
            keep = count
        else:
            keep = min(
                count - 1,
                max(args.min_per_class, int(round(count * args.db_ratio))),
            )
        selected = set(groups[:keep])
        database_groups.update(selected)
        database_counts[str(category)] = len(selected)

    query_groups = set(group_labels) - database_groups
    return (
        group_labels,
        database_groups,
        query_groups,
        database_counts,
    )


def main():
    args = parse_args()
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    (
        group_labels,
        database_groups,
        query_groups,
        database_class_counts,
    ) = build_database_groups(args)
    query_class_counts = Counter(
        group_labels[group] for group in query_groups
    )
    all_class_counts = Counter(group_labels.values())

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    split_path = OUT_ROOT / "object_split.csv"
    with split_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["annotation_id", "category", "split"])
        for group in sorted(group_labels):
            writer.writerow(
                [
                    group,
                    group_labels[group],
                    "database" if group in database_groups else "query",
                ]
            )

    summary = {}
    for mode in ["sam", "spectral", "combined"]:
        features, group_ids, categories = load_mode(mode)
        class_values = sorted(np.unique(categories).tolist())
        database_mask = np.asarray(
            [int(group) in database_groups for group in group_ids],
            dtype=bool,
        )
        query_mask = np.asarray(
            [int(group) in query_groups for group in group_ids],
            dtype=bool,
        )
        if np.any(database_mask & query_mask):
            raise ValueError(f"{mode}: database/query overlap")

        x_database = features[database_mask]
        x_query = features[query_mask]
        y_database = categories[database_mask]
        y_query = categories[query_mask]
        mean = x_database.mean(axis=0)
        scale = x_database.std(axis=0)
        scale = np.where(scale < 1e-6, 1.0, scale)
        x_database = ((x_database - mean) / scale).astype(np.float32)
        x_query = ((x_query - mean) / scale).astype(np.float32)
        if mode == "combined":
            sam_weight = np.sqrt(144.0 / 512.0)
            x_database[:, :512] *= sam_weight
            x_query[:, :512] *= sam_weight

        predictions, neighbors, distances = knn_predict(
            x_database,
            y_database,
            x_query,
            args.k,
        )
        metrics = multiclass_metrics(
            y_query,
            predictions,
            class_values,
        )

        out_dir = OUT_ROOT / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "vector_db.npz",
            features=x_database,
            labels=y_database,
            group_ids=group_ids[database_mask],
            class_values=np.asarray(class_values, dtype=np.int16),
            scaler_mean=mean,
            scaler_scale=scale,
            k=np.asarray([args.k], dtype=np.int16),
        )

        train_group_values = group_ids[database_mask]
        query_indices = np.where(query_mask)[0]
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
            for index, predicted, neighbor_ids, distance in zip(
                query_indices,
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
                        "|".join(
                            str(int(x))
                            for x in train_group_values[neighbor_ids]
                        ),
                        "|".join(
                            str(int(x))
                            for x in y_database[neighbor_ids]
                        ),
                        "|".join(f"{float(x):.6f}" for x in distance),
                    ]
                )

        report = {
            "mode": mode,
            "k": args.k,
            "requested_database_ratio": args.db_ratio,
            "minimum_objects_per_class": args.min_per_class,
            "database_samples": int(database_mask.sum()),
            "query_samples": int(query_mask.sum()),
            "database_objects": int(len(database_groups)),
            "query_objects": int(len(query_groups)),
            "feature_dim": int(features.shape[1]),
            "distance_weighting": (
                "SAM block scaled by sqrt(144/512)"
                if mode == "combined" else "none"
            ),
            "database_class_counts": {
                str(key): int(value)
                for key, value in sorted(
                    Counter(y_database.tolist()).items()
                )
            },
            "query_class_counts": {
                str(key): int(value)
                for key, value in sorted(Counter(y_query.tolist()).items())
            },
            "metrics": metrics,
            "class_values": class_values,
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
        summary[mode] = report
        print(
            f"{mode}: db={database_mask.sum()}, query={query_mask.sum()}, "
            f"acc={metrics['accuracy']:.4f}, "
            f"balanced_acc={metrics['balanced_accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}"
        )

    comparison = {
        "split": {
            "database_objects": int(len(database_groups)),
            "query_objects": int(len(query_groups)),
            "database_ratio": len(database_groups) / len(group_labels),
            "all_class_counts": {
                str(key): int(value)
                for key, value in sorted(all_class_counts.items())
            },
            "database_class_counts": database_class_counts,
            "query_class_counts": {
                str(key): int(value)
                for key, value in sorted(query_class_counts.items())
            },
        },
        "modes": summary,
    }
    (OUT_ROOT / "comparison_summary.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    labels = ["SAM", "高光谱", "SAM + 高光谱"]
    keys = ["sam", "spectral", "combined"]
    metric_names = ["accuracy", "balanced_accuracy", "macro_f1"]
    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(11, 6))
    for index, metric in enumerate(metric_names):
        values = [summary[key]["metrics"][metric] for key in keys]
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
    ax.set_title("20% database / 80% query - 5-NN")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "knn_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Saved: {OUT_ROOT}")


if __name__ == "__main__":
    main()
