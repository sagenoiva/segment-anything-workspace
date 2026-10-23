#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train a binary MLP on SAM mask-pooled features."""

import argparse
import copy
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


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
        "--data",
        default=r"workspace1\gt_mask_mlp\mask_features.npz",
    )
    parser.add_argument("--out-dir", default=r"workspace1\gt_mask_mlp")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=220)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
    )
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MaskMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 2),
        )

    def forward(self, features):
        return self.net(features)


class Standardizer:
    def __init__(self, mean, scale):
        self.mean = mean
        self.scale = scale

    @classmethod
    def fit(cls, features):
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        scale = np.where(scale < 1e-6, 1.0, scale)
        return cls(mean.astype(np.float32), scale.astype(np.float32))

    def transform(self, features):
        return ((features - self.mean) / self.scale).astype(np.float32)


def stratified_folds(labels, n_splits, seed):
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(n_splits)]
    for class_id in np.unique(labels):
        indices = np.where(labels == class_id)[0]
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % n_splits].append(int(index))
    return [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]


def class_weights(labels, device):
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = 1.0 / np.maximum(counts, 1.0)
    weights = weights / weights.sum() * len(weights)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def balanced_accuracy_from_confusion(confusion):
    tn, fp, fn, tp = confusion.ravel()
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    return 0.5 * (sensitivity + specificity)


def metrics_from_predictions(labels, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(np.int64)
    confusion = np.zeros((2, 2), dtype=np.int64)
    for target, prediction in zip(labels, predictions):
        confusion[int(target), int(prediction)] += 1

    tn, fp = confusion[0]
    fn, tp = confusion[1]
    precision_pos = tp / max(tp + fp, 1)
    recall_pos = tp / max(tp + fn, 1)
    f1_pos = 2 * precision_pos * recall_pos / max(precision_pos + recall_pos, 1e-9)
    precision_neg = tn / max(tn + fn, 1)
    recall_neg = tn / max(tn + fp, 1)
    f1_neg = 2 * precision_neg * recall_neg / max(precision_neg + recall_neg, 1e-9)

    return {
        "accuracy": float((predictions == labels).mean()),
        "balanced_accuracy": float(
            balanced_accuracy_from_confusion(confusion)
        ),
        "macro_f1": float((f1_pos + f1_neg) / 2),
        "farmland_precision": float(precision_pos),
        "farmland_recall": float(recall_pos),
        "farmland_f1": float(f1_pos),
        "other_precision": float(precision_neg),
        "other_recall": float(recall_neg),
        "other_f1": float(f1_neg),
        "auroc": float(binary_auroc(labels, probabilities)),
        "threshold": float(threshold),
        "confusion_matrix": confusion.tolist(),
    }


def binary_auroc(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0 or negatives == 0:
        return float("nan")

    order = np.argsort(probabilities, kind="mergesort")
    sorted_scores = probabilities[order]
    ranks = np.empty(len(probabilities), dtype=np.float64)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and sorted_scores[end] == sorted_scores[index]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        ranks[order[index:end]] = average_rank
        index = end

    positive_rank_sum = ranks[labels == 1].sum()
    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def find_best_threshold(labels, probabilities):
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        score = metrics_from_predictions(
            labels,
            probabilities,
            threshold,
        )["balanced_accuracy"]
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def make_loader(features, labels, batch_size, shuffle, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    dataset = TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(labels),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def evaluate(model, features, labels, device):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(features).to(device))
        probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    return metrics_from_predictions(labels, probabilities), probabilities


def train_model(
    train_features,
    train_labels,
    val_features,
    val_labels,
    device,
    max_epochs,
    patience,
    seed,
    fixed_epochs=None,
):
    set_seed(seed)
    standardizer = Standardizer.fit(train_features)
    x_train = standardizer.transform(train_features)
    x_val = standardizer.transform(val_features) if val_features is not None else None

    model = MaskMLP(train_features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=2e-3,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_labels, device))
    train_loader = make_loader(
        x_train,
        train_labels,
        batch_size=64,
        shuffle=True,
        seed=seed,
    )

    history = []
    best_state = None
    best_score = -1.0
    best_epoch = 0
    stale_epochs = 0
    epochs = fixed_epochs or max_epochs

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_labels)
            total_samples += len(batch_labels)

        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_samples, 1),
        }
        if x_val is not None:
            val_metrics, _ = evaluate(model, x_val, val_labels, device)
            score = val_metrics["balanced_accuracy"]
            row.update(
                {
                    "val_loss": None,
                    "val_balanced_accuracy": score,
                    "val_macro_f1": val_metrics["macro_f1"],
                }
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
        history.append(row)

        if x_val is not None and stale_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs

    return model, standardizer, history, best_epoch


def run_stratified_cv(features, labels, args, feature_mode):
    folds = stratified_folds(labels, args.folds, args.seed)
    oof_probabilities = np.zeros(len(labels), dtype=np.float32)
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
        oof_probabilities[val_indices] = probabilities
        fold_results.append(
            {
                "fold": fold_index,
                "best_epoch": best_epoch,
                "metrics": metrics,
            }
        )
        histories.append(history)

    threshold = find_best_threshold(labels, oof_probabilities)
    summary = metrics_from_predictions(labels, oof_probabilities, threshold)
    summary["threshold_0_5"] = metrics_from_predictions(
        labels,
        oof_probabilities,
        0.5,
    )
    return {
        "feature_mode": feature_mode,
        "folds": fold_results,
        "oof_metrics": summary,
        "best_epochs": [item["best_epoch"] for item in fold_results],
    }, oof_probabilities, histories


def run_tile_holdout(features, labels, tile_indices, epochs, args):
    results = []
    for tile_index, tile_name in enumerate(TILE_NAMES):
        test_mask = tile_indices == tile_index
        train_mask = ~test_mask
        if not test_mask.any() or len(np.unique(labels[train_mask])) < 2:
            continue
        model, standardizer, _, _ = train_model(
            features[train_mask],
            labels[train_mask],
            None,
            None,
            args.device,
            args.max_epochs,
            args.patience,
            args.seed + 100 + tile_index,
            fixed_epochs=max(epochs, 20),
        )
        metrics, probabilities = evaluate(
            model,
            standardizer.transform(features[test_mask]),
            labels[test_mask],
            args.device,
        )
        results.append(
            {
                "tile": tile_name,
                "test_samples": int(test_mask.sum()),
                "test_farmland": int((labels[test_mask] == 1).sum()),
                "test_other": int((labels[test_mask] == 0).sum()),
                "metrics": metrics,
            }
        )
    return results


def save_confusion_matrix(confusion, path):
    image = Image.new("RGB", (520, 300), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((16, 12), "Confusion matrix: rows=true, cols=predicted", fill=(0, 0, 0))
    labels = ["other", "farmland"]
    for row in range(2):
        for col in range(2):
            x0 = 180 + col * 130
            y0 = 70 + row * 95
            draw.rectangle((x0, y0, x0 + 120, y0 + 85), outline=(0, 0, 0))
            draw.text((x0 + 45, y0 + 32), str(int(confusion[row, col])), fill=(0, 0, 0))
    for index, label in enumerate(labels):
        draw.text((70, 95 + index * 95), label, fill=(0, 0, 0))
        draw.text((210 + index * 130, 45), label, fill=(0, 0, 0))
    image.save(path)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.data)
    mean_features = data["features_mean"].astype(np.float32)
    max_features = data["features_max"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)

    candidates = {
        "mean": mean_features,
        "mean_max": np.concatenate([mean_features, max_features], axis=1),
    }
    candidate_results = {}
    candidate_oof = {}
    candidate_histories = {}

    for feature_mode, features in candidates.items():
        print(f"Running stratified CV: {feature_mode}, shape={features.shape}")
        result, oof, histories = run_stratified_cv(
            features,
            labels,
            args,
            feature_mode,
        )
        candidate_results[feature_mode] = result
        candidate_oof[feature_mode] = oof
        candidate_histories[feature_mode] = histories
        metrics = result["oof_metrics"]
        print(
            f"  OOF balanced_acc={metrics['balanced_accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} "
            f"auroc={metrics['auroc']:.4f}"
        )

    selected_mode = max(
        candidate_results,
        key=lambda mode: (
            candidate_results[mode]["oof_metrics"]["balanced_accuracy"],
            candidate_results[mode]["oof_metrics"]["macro_f1"],
            candidate_results[mode]["oof_metrics"]["auroc"],
        ),
    )
    selected_features = candidates[selected_mode]
    selected_result = candidate_results[selected_mode]
    selected_oof = candidate_oof[selected_mode]
    threshold = selected_result["oof_metrics"]["threshold"]
    best_epochs = selected_result["best_epochs"]
    final_epochs = int(round(float(np.median(best_epochs))))
    print(
        f"Selected feature mode={selected_mode}, threshold={threshold:.3f}, "
        f"final_epochs={final_epochs}"
    )

    tile_results = run_tile_holdout(
        selected_features,
        labels,
        tile_indices,
        final_epochs,
        args,
    )
    tile_scores = [
        item["metrics"]["balanced_accuracy"]
        for item in tile_results
    ]
    if tile_scores:
        print(
            f"Tile holdout balanced_acc mean={np.mean(tile_scores):.4f}, "
            f"min={np.min(tile_scores):.4f}"
        )

    final_model, standardizer, final_history, _ = train_model(
        selected_features,
        labels,
        None,
        None,
        args.device,
        final_epochs,
        args.patience,
        args.seed + 999,
        fixed_epochs=final_epochs,
    )
    final_probabilities = evaluate(
        final_model,
        standardizer.transform(selected_features),
        labels,
        args.device,
    )[1]
    final_train_metrics = metrics_from_predictions(
        labels,
        final_probabilities,
        threshold,
    )

    checkpoint = {
        "state_dict": final_model.state_dict(),
        "input_dim": int(selected_features.shape[1]),
        "feature_mode": selected_mode,
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "threshold": float(threshold),
        "class_names": ["other", "farmland"],
        "classes": {"other": 0, "farmland": 1},
        "source_type_mapping": {
            "farmland": [1, 3],
            "other": [4, 6, 7, 8, 9],
        },
        "cv_metrics": selected_result,
        "tile_holdout": tile_results,
    }
    torch.save(checkpoint, out_dir / "mlp_binary.pt")

    with (out_dir / "oof_predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "annotation_id",
                "tile",
                "label",
                "probability_farmland",
                "predicted",
            ]
        )
        annotation_ids = data["annotation_ids"]
        for index in range(len(labels)):
            writer.writerow(
                [
                    index,
                    int(annotation_ids[index]),
                    TILE_NAMES[int(tile_indices[index])],
                    int(labels[index]),
                    float(selected_oof[index]),
                    int(selected_oof[index] >= threshold),
                ]
            )

    report = {
        "dataset": {
            "samples": int(len(labels)),
            "farmland": int((labels == 1).sum()),
            "other": int((labels == 0).sum()),
            "imbalance_ratio": float(
                (labels == 1).sum() / max((labels == 0).sum(), 1)
            ),
            "feature_shapes": {
                mode: list(features.shape)
                for mode, features in candidates.items()
            },
        },
        "selected_feature_mode": selected_mode,
        "selected_threshold": float(threshold),
        "final_epochs": final_epochs,
        "stratified_cv_candidates": candidate_results,
        "tile_holdout": tile_results,
        "tile_holdout_balanced_accuracy_mean": (
            float(np.mean(tile_scores)) if tile_scores else None
        ),
        "final_training_metrics": final_train_metrics,
        "checkpoint": str(out_dir / "mlp_binary.pt"),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "training_history.json").write_text(
        json.dumps(
            {
                "stratified_cv": candidate_histories,
                "final": final_history,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    save_confusion_matrix(
        np.asarray(selected_result["oof_metrics"]["confusion_matrix"]),
        out_dir / "confusion_matrix.png",
    )

    concise = {
        "samples": report["dataset"]["samples"],
        "farmland": report["dataset"]["farmland"],
        "other": report["dataset"]["other"],
        "selected_feature_mode": selected_mode,
        "threshold": round(threshold, 4),
        "oof_metrics": {
            key: round(value, 4) if isinstance(value, float) else value
            for key, value in selected_result["oof_metrics"].items()
            if key != "threshold_0_5"
        },
        "tile_holdout_balanced_accuracy_mean": (
            round(float(np.mean(tile_scores)), 4) if tile_scores else None
        ),
    }
    print(json.dumps(concise, ensure_ascii=False, indent=2))
    print(f"Saved model: {out_dir / 'mlp_binary.pt'}")


if __name__ == "__main__":
    main()
