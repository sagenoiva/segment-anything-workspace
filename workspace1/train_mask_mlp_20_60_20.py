#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train/evaluate the mask MLP with a 20/60/20 split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from train_mask_mlp import (
    TILE_NAMES,
    Standardizer,
    evaluate,
    find_best_threshold,
    metrics_from_predictions,
    save_confusion_matrix,
    train_model,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=r"workspace1\gt_mask_mlp\mask_features.npz",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace1\gt_mask_mlp\split_20_60_20",
    )
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def stratified_split(labels, seed):
    rng = np.random.RandomState(seed)
    train_indices = []
    predict_indices = []
    test_indices = []

    for class_id in np.unique(labels):
        indices = np.where(labels == class_id)[0]
        rng.shuffle(indices)
        class_count = len(indices)
        train_count = int(round(class_count * 0.20))
        test_count = int(round(class_count * 0.20))
        train_indices.extend(indices[:train_count].tolist())
        test_indices.extend(indices[-test_count:].tolist())
        predict_indices.extend(
            indices[train_count:class_count - test_count].tolist()
        )

    return (
        np.asarray(sorted(train_indices), dtype=np.int64),
        np.asarray(sorted(predict_indices), dtype=np.int64),
        np.asarray(sorted(test_indices), dtype=np.int64),
    )


def subset_summary(indices, labels, tile_indices):
    return {
        "samples": int(len(indices)),
        "farmland": int((labels[indices] == 1).sum()),
        "other": int((labels[indices] == 0).sum()),
        "tile_counts": {
            TILE_NAMES[tile_index]: int((tile_indices[indices] == tile_index).sum())
            for tile_index in range(len(TILE_NAMES))
        },
    }


def write_predictions(path, split_name, indices, labels, probabilities, threshold, data):
    annotation_ids = data["annotation_ids"]
    tile_indices = data["tile_indices"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "annotation_id",
                "source_id",
                "tile",
                "label",
                "probability_farmland",
                "predicted",
            ]
        )
        for index, probability in zip(indices, probabilities):
            writer.writerow(
                [
                    int(index),
                    int(annotation_ids[index]),
                    int(data["source_ids"][index]),
                    TILE_NAMES[int(tile_indices[index])],
                    int(labels[index]),
                    float(probability),
                    int(probability >= threshold),
                ]
            )
    print(f"Saved {split_name} predictions: {path}")


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.data)
    features = data["features_mean"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    annotation_ids = data["annotation_ids"].astype(np.int64)

    train_indices, predict_indices, test_indices = stratified_split(
        labels,
        args.seed,
    )

    model, standardizer, history, best_epoch = train_model(
        features[train_indices],
        labels[train_indices],
        features[predict_indices],
        labels[predict_indices],
        args.device,
        args.max_epochs,
        args.patience,
        args.seed,
    )

    predict_metrics_raw, predict_probabilities = evaluate(
        model,
        standardizer.transform(features[predict_indices]),
        labels[predict_indices],
        args.device,
    )
    threshold = find_best_threshold(
        labels[predict_indices],
        predict_probabilities,
    )
    predict_metrics = metrics_from_predictions(
        labels[predict_indices],
        predict_probabilities,
        threshold,
    )

    test_metrics, test_probabilities = evaluate(
        model,
        standardizer.transform(features[test_indices]),
        labels[test_indices],
        args.device,
    )
    test_metrics = metrics_from_predictions(
        labels[test_indices],
        test_probabilities,
        threshold,
    )
    test_metrics_at_0_5 = metrics_from_predictions(
        labels[test_indices],
        test_probabilities,
        0.5,
    )

    train_predictions = evaluate(
        model,
        standardizer.transform(features[train_indices]),
        labels[train_indices],
        args.device,
    )[1]
    train_metrics = metrics_from_predictions(
        labels[train_indices],
        train_predictions,
        threshold,
    )

    checkpoint = {
        "state_dict": model.state_dict(),
        "input_dim": int(features.shape[1]),
        "feature_mode": "mean",
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "threshold": float(threshold),
        "class_names": ["other", "farmland"],
        "classes": {"other": 0, "farmland": 1},
        "split": {
            "train_indices": train_indices,
            "predict_indices": predict_indices,
            "test_indices": test_indices,
        },
        "best_epoch": int(best_epoch),
    }
    torch.save(checkpoint, out_dir / "mlp_binary_20_60_20.pt")

    write_predictions(
        out_dir / "predict_set_predictions.csv",
        "predict",
        predict_indices,
        labels,
        predict_probabilities,
        threshold,
        data,
    )
    write_predictions(
        out_dir / "test_set_predictions.csv",
        "test",
        test_indices,
        labels,
        test_probabilities,
        threshold,
        data,
    )

    split_rows = []
    for split_name, indices in [
        ("train", train_indices),
        ("predict", predict_indices),
        ("test", test_indices),
    ]:
        for index in indices:
            split_rows.append(
                [
                    split_name,
                    int(index),
                    int(annotation_ids[index]),
                    TILE_NAMES[int(tile_indices[index])],
                    int(labels[index]),
                ]
            )
    with (out_dir / "split_assignments.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["split", "sample_index", "annotation_id", "tile", "label"]
        )
        writer.writerows(split_rows)

    report = {
        "split_ratio_requested": "20% train / 60% predict / 20% test",
        "seed": args.seed,
        "splits": {
            "train": subset_summary(train_indices, labels, tile_indices),
            "predict": subset_summary(predict_indices, labels, tile_indices),
            "test": subset_summary(test_indices, labels, tile_indices),
        },
        "training": {
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "best_epoch": int(best_epoch),
            "actual_epochs": len(history),
        },
        "selected_threshold_from_predict_set": float(threshold),
        "train_metrics": train_metrics,
        "predict_metrics": predict_metrics,
        "predict_metrics_at_0_5": predict_metrics_raw,
        "test_metrics": test_metrics,
        "test_metrics_at_0_5": test_metrics_at_0_5,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_confusion_matrix(
        np.asarray(test_metrics["confusion_matrix"]),
        out_dir / "test_confusion_matrix.png",
    )

    print(
        json.dumps(
            {
                "split_sizes": {
                    "train": int(len(train_indices)),
                    "predict": int(len(predict_indices)),
                    "test": int(len(test_indices)),
                },
                "best_epoch": int(best_epoch),
                "actual_epochs": len(history),
                "threshold": round(float(threshold), 4),
                "predict_metrics": {
                    key: round(value, 4) if isinstance(value, float) else value
                    for key, value in predict_metrics.items()
                },
                "test_metrics": {
                    key: round(value, 4) if isinstance(value, float) else value
                    for key, value in test_metrics.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Saved model: {out_dir / 'mlp_binary_20_60_20.pt'}")


if __name__ == "__main__":
    main()
