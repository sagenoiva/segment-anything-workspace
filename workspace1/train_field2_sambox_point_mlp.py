#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train pointwise three-branch SAM-box MLP and vote within every mask."""

import argparse
import copy
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_field2_amg_hsi_improved import (
    class_weights,
    grouped_stratified_split,
    set_seed,
)
from train_field2_mlp import (
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


class PointThreeBranchMLP(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.token_branch = nn.Sequential(
            nn.Linear(32, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, 32),
            nn.GELU(),
        )
        self.map_branch = nn.Sequential(
            nn.Linear(32, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, 32),
            nn.GELU(),
        )
        self.hsi_branch = nn.Sequential(
            nn.Linear(72, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(128, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(96, num_classes),
        )

    def forward(self, token, feature_map, hsi):
        return self.fusion(
            torch.cat(
                [
                    self.token_branch(token),
                    self.map_branch(feature_map),
                    self.hsi_branch(hsi),
                ],
                dim=1,
            )
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=r"workspace20_sambox\sambox_point_features.npz",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace20_sambox\model",
    )
    parser.add_argument("--max-epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def evaluate_points(
    model,
    token,
    feature_map,
    hsi,
    point_mask_index,
    point_weights,
    validation_mask_indices,
    validation_labels,
    validation_soft_labels,
    class_values,
    device,
):
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(token).to(device),
            torch.from_numpy(feature_map).to(device),
            torch.from_numpy(hsi).to(device),
        )
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    mask_rows = {
        int(index): position
        for position, index in enumerate(validation_mask_indices.tolist())
    }
    sums = np.zeros(
        (len(validation_mask_indices), len(class_values)),
        dtype=np.float64,
    )
    for probability, mask_index, weight in zip(
        probabilities,
        point_mask_index.tolist(),
        point_weights.tolist(),
    ):
        row = mask_rows.get(int(mask_index))
        if row is not None:
            sums[row] += probability * float(weight)
    predictions = sums.argmax(axis=1)
    metrics = multiclass_metrics(
        validation_labels,
        predictions,
        class_values,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        log_probabilities = np.log(np.clip(sums, 1e-8, 1.0))
    validation_loss = float(
        -np.sum(validation_soft_labels * log_probabilities)
        / max(len(validation_labels), 1)
    )
    return metrics, predictions, sums, validation_loss


def save_curve(history, path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(epochs, [row["train_loss"] for row in history])
    axes[0].plot(epochs, [row["val_loss"] for row in history])
    axes[0].set_ylabel("Loss")
    axes[0].legend(["Train", "Validation"])
    axes[1].plot(epochs, [row["train_accuracy"] for row in history])
    axes[1].plot(epochs, [row["val_accuracy"] for row in history])
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history])
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend(
        ["Train point accuracy", "Validation mask accuracy", "Mask macro-F1"]
    )
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return True


def main():
    args = parse_args()
    set_seed(args.seed)
    data = np.load(args.data)
    point_token = data["point_token"].astype(np.float32)
    point_map = data["point_map"].astype(np.float32)
    point_hsi = data["point_hsi"].astype(np.float32)
    point_soft = data["point_soft_labels"].astype(np.float32)
    point_weights = data["point_weights"].astype(np.float32)
    point_mask_index = data["point_mask_index"].astype(np.int64)
    category_values = data["labels"].astype(np.int64)
    group_ids = data["group_ids"].astype(np.int64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    soft_labels = data["soft_labels"].astype(np.float32)
    class_values = data["class_values"].astype(np.int64).tolist()
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in category_values],
        dtype=np.int64,
    )
    train_groups, validation_groups, split_rows = (
        grouped_stratified_split(
            group_ids,
            category_values,
            args.validation_fraction,
            args.seed,
        )
    )
    train_mask_indices = np.where(
        np.isin(group_ids, list(train_groups))
    )[0]
    validation_mask_indices = np.where(
        np.isin(group_ids, list(validation_groups))
    )[0]
    train_mask_set = set(train_mask_indices.tolist())
    validation_mask_set = set(validation_mask_indices.tolist())
    train_point_mask = np.asarray(
        [int(value) in train_mask_set for value in point_mask_index],
        dtype=bool,
    )
    validation_point_mask = np.asarray(
        [int(value) in validation_mask_set for value in point_mask_index],
        dtype=bool,
    )
    train_points = np.where(train_point_mask)[0]
    validation_points = np.where(validation_point_mask)[0]

    token_standardizer = Standardizer.fit(point_token[train_points])
    map_standardizer = Standardizer.fit(point_map[train_points])
    hsi_standardizer = Standardizer.fit(point_hsi[train_points])
    token_train = np.clip(
        token_standardizer.transform(point_token[train_points]),
        -8.0,
        8.0,
    )
    token_validation = np.clip(
        token_standardizer.transform(point_token[validation_points]),
        -8.0,
        8.0,
    )
    map_train = np.clip(
        map_standardizer.transform(point_map[train_points]),
        -8.0,
        8.0,
    )
    map_validation = np.clip(
        map_standardizer.transform(point_map[validation_points]),
        -8.0,
        8.0,
    )
    hsi_train = np.clip(
        hsi_standardizer.transform(point_hsi[train_points]),
        -8.0,
        8.0,
    )
    hsi_validation = np.clip(
        hsi_standardizer.transform(point_hsi[validation_points]),
        -8.0,
        8.0,
    )
    soft_train = point_soft[train_points]
    soft_validation = point_soft[validation_points]
    weights_train = point_weights[train_points]
    weights_validation = point_weights[validation_points]
    point_mask_validation = point_mask_index[validation_points]

    class_mass = np.zeros(len(class_values), dtype=np.float64)
    for target, weight in zip(soft_train, weights_train):
        class_mass += target * weight
    class_weight_tensor = torch.tensor(
        1.0 / np.power(np.maximum(class_mass, 1.0), 0.70),
        dtype=torch.float32,
    )
    class_weight_tensor /= class_weight_tensor.mean()
    class_weight_tensor = torch.clamp(
        class_weight_tensor,
        0.5,
        6.0,
    )
    focal_alpha = torch.sqrt(class_weight_tensor)
    focal_alpha /= focal_alpha.mean()
    criterion = SoftTargetFocalDiceLoss(
        class_weights=class_weight_tensor,
        focal_alpha=focal_alpha,
    ).to(args.device)
    model = PointThreeBranchMLP(len(class_values)).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=6e-4,
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.max_epochs,
        eta_min=1e-5,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(token_train),
            torch.from_numpy(map_train),
            torch.from_numpy(hsi_train),
            torch.from_numpy(soft_train),
            torch.from_numpy(weights_train),
        ),
        batch_size=1024,
        shuffle=True,
        generator=generator,
    )
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    print(
        f"parameters={parameter_count}, train_points={len(train_points)}, "
        f"validation_points={len(validation_points)}, "
        f"train_masks={len(train_mask_indices)}, "
        f"validation_masks={len(validation_mask_indices)}"
    )

    history = []
    best_state = None
    best_epoch = 0
    best_score = (-1.0, -1.0)
    stale = 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        loss_sum = 0.0
        weight_sum = 0.0
        correct = 0
        for (
            batch_token,
            batch_map,
            batch_hsi,
            batch_targets,
            batch_weights,
        ) in loader:
            batch_token = batch_token.to(args.device)
            batch_map = batch_map.to(args.device)
            batch_hsi = batch_hsi.to(args.device)
            batch_targets = batch_targets.to(args.device)
            batch_weights = batch_weights.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_token, batch_map, batch_hsi)
            loss = criterion(
                logits,
                batch_targets,
                sample_weights=batch_weights,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * float(batch_weights.sum())
            weight_sum += float(batch_weights.sum())
            correct += int(
                (
                    logits.argmax(dim=1)
                    == batch_targets.argmax(dim=1)
                ).sum()
            )
        scheduler.step()
        (
            validation_metrics,
            _,
            _,
            validation_loss,
        ) = evaluate_points(
            model,
            token_validation,
            map_validation,
            hsi_validation,
            point_mask_validation,
            weights_validation,
            validation_mask_indices,
            labels[validation_mask_indices],
            soft_labels[validation_mask_indices],
            class_values,
            args.device,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(weight_sum, 1e-8),
            "val_loss": validation_loss,
            "train_accuracy": correct / max(len(train_points), 1),
            "val_accuracy": validation_metrics["accuracy"],
            "val_balanced_accuracy": validation_metrics[
                "balanced_accuracy"
            ],
            "val_macro_f1": validation_metrics["macro_f1"],
        }
        history.append(row)
        score = (
            validation_metrics["macro_f1"],
            validation_metrics["balanced_accuracy"],
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 20 == 0:
            print(
                f"epoch={epoch} loss={row['train_loss']:.4f} "
                f"val_loss={row['val_loss']:.4f} "
                f"val_acc={row['val_accuracy']:.4f} "
                f"val_f1={row['val_macro_f1']:.4f}"
            )
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    (
        validation_metrics,
        validation_predictions,
        validation_probabilities,
        validation_loss,
    ) = evaluate_points(
        model,
        token_validation,
        map_validation,
        hsi_validation,
        point_mask_validation,
        weights_validation,
        validation_mask_indices,
        labels[validation_mask_indices],
        soft_labels[validation_mask_indices],
        class_values,
        args.device,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "architecture": "sambox_point_three_branch_mlp",
        "parameter_count": int(parameter_count),
        "token_dim": 32,
        "feature_map_dim": 32,
        "hyperspectral_dim": 72,
        "num_classes": len(class_values),
        "class_values": [int(value) for value in class_values],
        "token_mean": token_standardizer.mean,
        "token_scale": token_standardizer.scale,
        "feature_map_mean": map_standardizer.mean,
        "feature_map_scale": map_standardizer.scale,
        "hsi_mean": hsi_standardizer.mean,
        "hsi_scale": hsi_standardizer.scale,
        "feature_clip": [-8.0, 8.0],
        "best_epoch": int(best_epoch),
    }
    torch.save(checkpoint, out_dir / "mlp_sambox_point.pt")
    with (out_dir / "predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "annotation_id",
                "mask_id",
                "tile_index",
                "true_category",
                "predicted_category",
                "confidence",
            ]
        )
        for row_index, mask_index in enumerate(
            validation_mask_indices.tolist()
        ):
            writer.writerow(
                [
                    int(group_ids[mask_index]),
                    int(mask_ids[mask_index]),
                    int(tile_indices[mask_index]),
                    int(category_values[mask_index]),
                    int(
                        class_values[
                            int(validation_predictions[row_index])
                        ]
                    ),
                    float(
                        validation_probabilities[
                            row_index,
                            int(validation_predictions[row_index]),
                        ]
                    ),
                ]
            )
    with (out_dir / "mask_vote_probabilities.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "annotation_id",
                "mask_id",
                "tile_index",
                "true_category",
                "predicted_category",
            ]
            + [
                f"probability_class_{class_value}"
                for class_value in class_values
            ]
        )
        for row_index, mask_index in enumerate(
            validation_mask_indices.tolist()
        ):
            writer.writerow(
                [
                    int(group_ids[mask_index]),
                    int(mask_ids[mask_index]),
                    int(tile_indices[mask_index]),
                    int(category_values[mask_index]),
                    int(
                        class_values[
                            int(validation_predictions[row_index])
                        ]
                    ),
                ]
                + [
                    float(value)
                    for value in validation_probabilities[row_index]
                ]
            )
    with (out_dir / "split_assignments.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "annotation_id",
                "mask_id",
                "tile_index",
                "split",
                "category",
            ]
        )
        for index in train_mask_indices:
            writer.writerow(
                [
                    int(group_ids[index]),
                    int(mask_ids[index]),
                    int(tile_indices[index]),
                    "train",
                    int(category_values[index]),
                ]
            )
        for index in validation_mask_indices:
            writer.writerow(
                [
                    int(group_ids[index]),
                    int(mask_ids[index]),
                    int(tile_indices[index]),
                    "validation",
                    int(category_values[index]),
                ]
            )
    with (out_dir / "per_class_metrics.csv").open(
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
                "support",
            ]
        )
        for class_value in class_values:
            item = validation_metrics["per_class"][str(int(class_value))]
            writer.writerow(
                [
                    int(class_value),
                    item["precision"],
                    item["recall"],
                    item["f1"],
                    item["support"],
                ]
            )
    report = {
        "architecture": "sambox_point_three_branch_mlp",
        "parameters": int(parameter_count),
        "masks": int(len(labels)),
        "points": int(len(point_token)),
        "train_points": int(len(train_points)),
        "validation_points": int(len(validation_points)),
        "train_masks": int(len(train_mask_indices)),
        "validation_masks": int(len(validation_mask_indices)),
        "train_groups": int(len(train_groups)),
        "validation_groups": int(len(validation_groups)),
        "token_dim": 32,
        "feature_map_dim": 32,
        "hyperspectral_dim": 72,
        "class_values": [int(value) for value in class_values],
        "best_epoch": int(best_epoch),
        "actual_epochs": len(history),
        "validation_loss": float(validation_loss),
        "validation_metrics": validation_metrics,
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
        np.asarray(validation_metrics["confusion_matrix"]),
        class_values,
        out_dir / "validation_confusion_matrix.png",
    )
    curve_saved = save_curve(history, out_dir / "loss_accuracy.png")
    print(
        json.dumps(
            {
                "parameters": int(parameter_count),
                "train_masks": int(len(train_mask_indices)),
                "validation_masks": int(len(validation_mask_indices)),
                "best_epoch": int(best_epoch),
                "actual_epochs": len(history),
                "train_loss": history[best_epoch - 1]["train_loss"],
                "validation_loss": float(validation_loss),
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_balanced_accuracy": validation_metrics[
                    "balanced_accuracy"
                ],
                "validation_macro_f1": validation_metrics["macro_f1"],
                "curve_saved": curve_saved,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
