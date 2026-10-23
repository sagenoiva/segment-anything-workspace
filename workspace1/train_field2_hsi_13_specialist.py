#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train an HSI-only crop/bare-farmland specialist for classes 1 and 3."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_field2_amg_hsi_improved import (
    class_weights,
    set_seed,
)
from train_field2_mlp import Standardizer, multiclass_metrics
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=r"workspace15_final\train_dataset\mask_features.npz",
    )
    parser.add_argument(
        "--soft-targets",
        default=r"workspace15_final\train_dataset\soft_targets.npz",
    )
    parser.add_argument(
        "--base-split",
        default=(
            r"workspace21_sam_multilevel"
            r"\model_no_mixup\split_assignments.csv"
        ),
    )
    parser.add_argument(
        "--base-predictions",
        default=(
            r"workspace21_sam_multilevel"
            r"\model_no_mixup\predictions.csv"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace24_hsi_13_refine\model",
    )
    parser.add_argument(
        "--band-list",
        default="",
        help="Comma-separated 1-based bands; empty uses all 72 bands.",
    )
    parser.add_argument(
        "--feature-kind",
        choices=["mean", "mean_std"],
        default="mean_std",
    )
    parser.add_argument("--max-epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


class HSI13Classifier(nn.Module):
    def __init__(self, input_dim=144):
        super().__init__()
        hidden1 = 128 if input_dim <= 12 else 256
        hidden2 = 64 if input_dim <= 12 else 128
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(hidden1, hidden2),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(hidden2, 2),
        )

    def forward(self, features):
        return self.net(features)


def evaluate(model, features, labels, device):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(features).to(device))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    predictions = probabilities.argmax(axis=1)
    metrics = multiclass_metrics(labels, predictions, [1, 3])
    return metrics, predictions, probabilities


def policy_metrics(true_categories, base_categories, specialist_categories, specialist_confidence, threshold):
    corrected = base_categories.copy()
    eligible = np.isin(base_categories, [1, 3])
    switch = (
        eligible
        & (specialist_categories != base_categories)
        & (specialist_confidence >= threshold)
    )
    corrected[switch] = specialist_categories[switch]
    correct = corrected == true_categories
    recalls = []
    f1_scores = []
    for class_value in (1, 3):
        true_mask = true_categories == class_value
        predicted_mask = corrected == class_value
        tp = int((true_mask & predicted_mask).sum())
        fp = int((~true_mask & predicted_mask).sum())
        fn = int((true_mask & ~predicted_mask).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        recalls.append(recall)
        f1_scores.append(f1)
    return {
        "threshold": float(threshold),
        "switches": int(switch.sum()),
        "accuracy": float(correct.mean()),
        "eligible_accuracy": float(correct[eligible].mean()),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_scores)),
    }, corrected


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    data = np.load(args.data)
    soft_data = np.load(args.soft_targets)
    source_features = data["hyperspectral_features"].astype(np.float32)
    categories = data["labels"].astype(np.int64)
    sample_indices = np.arange(len(categories))
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    soft = soft_data["soft_labels"].astype(np.float32)
    soft_classes = [
        int(value) for value in soft_data["class_values"].tolist()
    ]
    class_to_index = {
        value: index for index, value in enumerate(soft_classes)
    }

    split_by_sample = {}
    with Path(args.base_split).open(
        encoding="utf-8",
        newline="",
    ) as handle:
        for row in csv.DictReader(handle):
            split_by_sample[int(row["sample_index"])] = row["split"]
    split_values = np.asarray(
        [split_by_sample[int(index)] for index in sample_indices]
    )
    selected = np.isin(categories, [1, 3])
    if args.band_list:
        selected_bands = [
            int(value) for value in args.band_list.split(",") if value
        ]
    else:
        selected_bands = list(range(1, 73))
    band_indices = [value - 1 for value in selected_bands]
    feature_parts = [source_features[:, band_indices]]
    if args.feature_kind == "mean_std":
        feature_parts.append(source_features[:, 72 + np.asarray(band_indices)])
    source_features = np.concatenate(feature_parts, axis=1)
    train_indices = np.where(selected & (split_values == "training"))[0]
    validation_indices = np.where(
        selected & (split_values == "validation")
    )[0]

    soft_13 = np.stack(
        [
            soft[:, class_to_index[1]],
            soft[:, class_to_index[3]],
        ],
        axis=1,
    )
    soft_13 /= np.maximum(
        soft_13.sum(axis=1, keepdims=True),
        1e-8,
    )
    binary_labels = (categories == 3).astype(np.int64)
    standardizer = Standardizer.fit(source_features[train_indices])
    x_train = np.clip(
        standardizer.transform(source_features[train_indices]),
        -8.0,
        8.0,
    ).astype(np.float32)
    x_validation = np.clip(
        standardizer.transform(source_features[validation_indices]),
        -8.0,
        8.0,
    ).astype(np.float32)
    y_train = binary_labels[train_indices]
    y_train_soft = soft_13[train_indices]
    y_validation = binary_labels[validation_indices]

    model = HSI13Classifier(source_features.shape[1]).to(device)
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=7e-4,
        weight_decay=6e-3,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.max_epochs,
        eta_min=1e-5,
    )
    weights = class_weights(
        y_train,
        2,
        power=0.70,
        cap=5.0,
    )
    focal_alpha = torch.sqrt(weights)
    focal_alpha /= focal_alpha.mean()
    criterion = SoftTargetFocalDiceLoss(
        class_weights=weights,
        focal_alpha=focal_alpha,
    ).to(device)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(y_train_soft),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"parameters={parameter_count}, train={len(train_indices)}, "
        f"validation={len(validation_indices)}"
    )
    history = []
    best_state = None
    best_epoch = 0
    best_score = (-1.0, -1.0)
    stale = 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for batch_x, batch_soft in loader:
            batch_x = batch_x.to(device)
            batch_soft = batch_soft.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_soft)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch_x)
            sample_count += len(batch_x)
        scheduler.step()
        metrics, _, _ = evaluate(
            model,
            x_validation,
            y_validation,
            device,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(sample_count, 1),
            "val_accuracy": metrics["accuracy"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "val_macro_f1": metrics["macro_f1"],
        }
        history.append(row)
        score = (metrics["macro_f1"], metrics["balanced_accuracy"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch={epoch} loss={row['train_loss']:.4f} "
                f"val_acc={metrics['accuracy']:.4f} "
                f"val_bal={metrics['balanced_accuracy']:.4f} "
                f"val_f1={metrics['macro_f1']:.4f}"
            )
        if stale >= args.patience:
            break

    model.load_state_dict(best_state)
    metrics, specialist_indices, specialist_probabilities = evaluate(
        model,
        x_validation,
        y_validation,
        device,
    )
    specialist_categories = np.where(
        specialist_indices == 0,
        1,
        3,
    )
    specialist_confidence = specialist_probabilities.max(axis=1)
    base_by_sample = {}
    with Path(args.base_predictions).open(
        encoding="utf-8",
        newline="",
    ) as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "validation":
                base_by_sample[int(row["sample_index"])] = int(
                    row["predicted_category"]
                )
    true_categories = categories[validation_indices]
    base_categories = np.asarray(
        [
            base_by_sample.get(int(index), -1)
            for index in validation_indices
        ],
        dtype=np.int64,
    )
    policy_rows = []
    policies = np.arange(0.50, 0.96, 0.05)
    for threshold in policies:
        row, _ = policy_metrics(
            true_categories,
            base_categories,
            specialist_categories,
            specialist_confidence,
            threshold,
        )
        policy_rows.append(row)
    best_policy = max(
        policy_rows,
        key=lambda row: (
            row["macro_f1"],
            row["balanced_accuracy"],
            row["accuracy"],
            row["eligible_accuracy"],
        ),
    )
    selected_threshold = float(best_policy["threshold"])
    selected_policy, corrected_categories = policy_metrics(
        true_categories,
        base_categories,
        specialist_categories,
        specialist_confidence,
        selected_threshold,
    )
    baseline_correct = (base_categories == true_categories).mean()

    checkpoint = {
        "state_dict": model.state_dict(),
        "architecture": "hsi_only_class_1_3",
        "parameter_count": int(parameter_count),
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "feature_clip": [-8.0, 8.0],
        "best_epoch": int(best_epoch),
        "selected_threshold": selected_threshold,
        "classes": [1, 3],
        "selected_bands": selected_bands,
        "feature_kind": args.feature_kind,
        "input_dim": int(source_features.shape[1]),
    }
    torch.save(checkpoint, out_dir / "hsi_13_specialist.pt")
    with (out_dir / "predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "tile_index",
                "mask_id",
                "true_category",
                "base_category",
                "specialist_category",
                "specialist_confidence",
                "corrected_category",
            ]
        )
        for position, sample_index in enumerate(validation_indices):
            writer.writerow(
                [
                    int(sample_index),
                    int(tile_indices[sample_index]),
                    int(mask_ids[sample_index]),
                    int(true_categories[position]),
                    int(base_categories[position]),
                    int(specialist_categories[position]),
                    float(specialist_confidence[position]),
                    int(corrected_categories[position]),
                ]
            )
    with (out_dir / "policy_search.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "threshold",
                "switches",
                "accuracy",
                "eligible_accuracy",
                "balanced_accuracy",
                "macro_f1",
            ],
        )
        writer.writeheader()
        writer.writerows(policy_rows)
    (out_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    details = {
        "architecture": "hsi_only_class_1_3",
        "parameters": int(parameter_count),
        "selected_bands": selected_bands,
        "feature_kind": args.feature_kind,
        "input_dim": int(source_features.shape[1]),
        "training_masks": int(len(train_indices)),
        "validation_masks": int(len(validation_indices)),
        "best_epoch": int(best_epoch),
        "actual_epochs": int(len(history)),
        "specialist_validation_metrics": metrics,
        "baseline_validation_accuracy_1_3": float(baseline_correct),
        "selected_threshold": selected_threshold,
        "selected_policy_metrics": selected_policy,
        "policy_search": policy_rows,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "parameters": parameter_count,
                "best_epoch": best_epoch,
                "actual_epochs": len(history),
                "specialist_validation": {
                    key: metrics[key]
                    for key in (
                        "accuracy",
                        "balanced_accuracy",
                        "macro_f1",
                    )
                },
                "baseline_accuracy_1_3": float(baseline_correct),
                "selected_threshold": selected_threshold,
                "selected_policy": selected_policy,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
