#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train the mask-domain MLP with an 80/20 split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from train_mask_mlp import (
    TILE_NAMES,
    evaluate,
    find_best_threshold,
    make_loader,
    metrics_from_predictions,
    stratified_folds,
    train_model,
)


ANNOTATED_TILES = [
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
        "--data",
        default=r"workspace1\gt_mask_mlp\amg_domain\mask_features.npz",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace8\model_80_20",
    )
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def stratified_80_20(labels, seed):
    rng = np.random.RandomState(seed)
    train_indices = []
    test_indices = []
    for class_id in np.unique(labels):
        indices = np.where(labels == class_id)[0]
        rng.shuffle(indices)
        train_count = int(round(len(indices) * 0.80))
        train_indices.extend(indices[:train_count].tolist())
        test_indices.extend(indices[train_count:].tolist())
    return (
        np.asarray(sorted(train_indices), dtype=np.int64),
        np.asarray(sorted(test_indices), dtype=np.int64),
    )


def run_cv(features, labels, args, mode):
    folds = stratified_folds(labels, 5, args.seed)
    oof = np.zeros(len(labels), dtype=np.float32)
    fold_results = []
    histories = []

    for fold_index, val_indices in enumerate(folds):
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[val_indices] = False
        train_indices = np.where(train_mask)[0]
        model, standardizer, history, best_epoch = train_model(
            features[train_indices],
            labels[train_indices],
            features[val_indices],
            labels[val_indices],
            args.device,
            args.max_epochs,
            args.patience,
            args.seed + fold_index,
        )
        metrics, probabilities = evaluate(
            model,
            standardizer.transform(features[val_indices]),
            labels[val_indices],
            args.device,
        )
        oof[val_indices] = probabilities
        fold_results.append(
            {
                "fold": fold_index,
                "best_epoch": int(best_epoch),
                "actual_epochs": len(history),
                "metrics_at_0_5": metrics,
            }
        )
        histories.append(history)

    threshold = find_best_threshold(labels, oof)
    metrics = metrics_from_predictions(labels, oof, threshold)
    return {
        "mode": mode,
        "threshold": float(threshold),
        "oof_metrics": metrics,
        "folds": fold_results,
        "best_epochs": [item["best_epoch"] for item in fold_results],
    }, oof, histories


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.data)
    mean_features = data["features_mean"].astype(np.float32)
    max_features = data["features_max"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)

    train_indices, test_indices = stratified_80_20(labels, args.seed)
    train_labels = labels[train_indices]
    test_labels = labels[test_indices]
    print(
        f"train={len(train_indices)} "
        f"(farm={int((train_labels == 1).sum())}, "
        f"other={int((train_labels == 0).sum())})"
    )
    print(
        f"test={len(test_indices)} "
        f"(farm={int((test_labels == 1).sum())}, "
        f"other={int((test_labels == 0).sum())})"
    )

    candidates = {
        "mean": mean_features,
        "mean_max": np.concatenate([mean_features, max_features], axis=1),
    }
    cv_results = {}
    cv_oof = {}
    cv_histories = {}
    for mode, features in candidates.items():
        print(f"CV mode={mode}, shape={features.shape}")
        result, oof, histories = run_cv(
            features[train_indices],
            train_labels,
            args,
            mode,
        )
        cv_results[mode] = result
        cv_oof[mode] = oof
        cv_histories[mode] = histories
        metrics = result["oof_metrics"]
        print(
            f"  threshold={result['threshold']:.3f} "
            f"balanced_acc={metrics['balanced_accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f}"
        )

    selected_mode = max(
        cv_results,
        key=lambda mode: (
            cv_results[mode]["oof_metrics"]["balanced_accuracy"],
            cv_results[mode]["oof_metrics"]["macro_f1"],
        ),
    )
    features = candidates[selected_mode]
    threshold = cv_results[selected_mode]["threshold"]
    final_epochs = int(
        round(float(np.median(cv_results[selected_mode]["best_epochs"])))
    )
    final_epochs = max(final_epochs, 20)
    print(
        f"selected_mode={selected_mode} threshold={threshold:.3f} "
        f"final_epochs={final_epochs}"
    )

    model, standardizer, final_history, _ = train_model(
        features[train_indices],
        train_labels,
        None,
        None,
        args.device,
        final_epochs,
        args.patience,
        args.seed + 1000,
        fixed_epochs=final_epochs,
    )
    test_metrics, test_probabilities = evaluate(
        model,
        standardizer.transform(features[test_indices]),
        test_labels,
        args.device,
    )
    test_metrics = metrics_from_predictions(
        test_labels,
        test_probabilities,
        threshold,
    )
    test_metrics_at_0_5 = metrics_from_predictions(
        test_labels,
        test_probabilities,
        0.5,
    )

    checkpoint = {
        "state_dict": model.state_dict(),
        "input_dim": int(features.shape[1]),
        "feature_mode": selected_mode,
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "threshold": float(threshold),
        "threshold_0_5": 0.5,
        "class_names": ["other", "farmland"],
        "classes": {"other": 0, "farmland": 1},
        "training_domain": "AMG masks, GT purity>=0.8, coverage>=0.5",
    }
    torch.save(checkpoint, out_dir / "mlp_amg_80_20.pt")

    with (out_dir / "test_predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "mask_id",
                "tile",
                "label",
                "probability_farmland",
                "predicted",
            ]
        )
        for index, probability in zip(test_indices, test_probabilities):
            writer.writerow(
                [
                    int(mask_ids[index]),
                    ANNOTATED_TILES[int(tile_indices[index])],
                    int(labels[index]),
                    float(probability),
                    int(probability >= threshold),
                ]
            )

    report = {
        "split": {
            "train": {
                "samples": int(len(train_indices)),
                "farmland": int((train_labels == 1).sum()),
                "other": int((train_labels == 0).sum()),
            },
            "test": {
                "samples": int(len(test_indices)),
                "farmland": int((test_labels == 1).sum()),
                "other": int((test_labels == 0).sum()),
            },
        },
        "selected_mode": selected_mode,
        "selected_threshold": float(threshold),
        "final_epochs": int(final_epochs),
        "cv": cv_results,
        "test_metrics": test_metrics,
        "test_metrics_at_0_5": test_metrics_at_0_5,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "training_history.json").write_text(
        json.dumps(
            {"cv": cv_histories, "final": final_history},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved model: {out_dir / 'mlp_amg_80_20.pt'}")


if __name__ == "__main__":
    main()
