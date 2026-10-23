#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train the SAM box-prompt feature MLP with an 80/20 grouped split."""

import argparse
import copy
import csv
import json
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


class SamboxThreeBranchMLP(nn.Module):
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
        self.feature_map_branch = nn.Sequential(
            nn.Linear(32, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(64, 32),
            nn.GELU(),
        )
        self.hyperspectral_branch = nn.Sequential(
            nn.Linear(144, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, num_classes),
        )

    def forward(self, token, feature_map, hyperspectral):
        return self.fusion(
            torch.cat(
                [
                    self.token_branch(token),
                    self.feature_map_branch(feature_map),
                    self.hyperspectral_branch(hyperspectral),
                ],
                dim=1,
            )
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=r"workspace20_sambox\sambox_features.npz",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace20_sambox\model",
    )
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def evaluate(
    model,
    token,
    feature_map,
    hyperspectral,
    labels,
    device,
    class_values,
):
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(token).to(device),
            torch.from_numpy(feature_map).to(device),
            torch.from_numpy(hyperspectral).to(device),
        )
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    predictions = probabilities.argmax(axis=1)
    return (
        multiclass_metrics(labels, predictions, class_values),
        predictions,
        probabilities,
    )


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
    axes[1].legend(["Train accuracy", "Validation accuracy", "Val macro-F1"])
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
    token_features = data["token_features"].astype(np.float32)
    feature_map_features = data["upscaled_mean"].astype(np.float32)
    hyperspectral_features = np.concatenate(
        [
            data["hsi_mean"].astype(np.float32),
            data["hsi_std"].astype(np.float32),
        ],
        axis=1,
    )
    category_values = data["labels"].astype(np.int64)
    group_ids = data["group_ids"].astype(np.int64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    soft_labels = data["soft_labels"].astype(np.float32)
    class_values = sorted(np.unique(category_values).tolist())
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
    train_indices = np.where(
        np.isin(group_ids, list(train_groups))
    )[0]
    validation_indices = np.where(
        np.isin(group_ids, list(validation_groups))
    )[0]
    token_standardizer = Standardizer.fit(token_features[train_indices])
    map_standardizer = Standardizer.fit(
        feature_map_features[train_indices]
    )
    hsi_standardizer = Standardizer.fit(
        hyperspectral_features[train_indices]
    )
    token_train = np.clip(
        token_standardizer.transform(token_features[train_indices]),
        -8.0,
        8.0,
    )
    token_validation = np.clip(
        token_standardizer.transform(token_features[validation_indices]),
        -8.0,
        8.0,
    )
    map_train = np.clip(
        map_standardizer.transform(feature_map_features[train_indices]),
        -8.0,
        8.0,
    )
    map_validation = np.clip(
        map_standardizer.transform(
            feature_map_features[validation_indices]
        ),
        -8.0,
        8.0,
    )
    hsi_train = np.clip(
        hsi_standardizer.transform(
            hyperspectral_features[train_indices]
        ),
        -8.0,
        8.0,
    )
    hsi_validation = np.clip(
        hsi_standardizer.transform(
            hyperspectral_features[validation_indices]
        ),
        -8.0,
        8.0,
    )
    y_train_hard = labels[train_indices]
    y_validation = labels[validation_indices]
    y_train_soft = soft_labels[train_indices]
    y_validation_soft = soft_labels[validation_indices]

    model = SamboxThreeBranchMLP(len(class_values)).to(
        args.device
    )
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
    weights = class_weights(
        y_train_hard,
        len(class_values),
        power=0.70,
        cap=6.0,
    )
    focal_alpha = torch.sqrt(weights)
    focal_alpha /= focal_alpha.mean()
    criterion = SoftTargetFocalDiceLoss(
        class_weights=weights,
        focal_alpha=focal_alpha,
    ).to(args.device)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(token_train),
            torch.from_numpy(map_train),
            torch.from_numpy(hsi_train),
            torch.from_numpy(y_train_soft),
        ),
        batch_size=128,
        shuffle=True,
        generator=generator,
    )
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    print(
        f"parameters={parameter_count}, train={len(train_indices)}, "
        f"validation={len(validation_indices)}, "
        f"train_groups={len(train_groups)}, "
        f"validation_groups={len(validation_groups)}"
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
        train_correct = 0
        for (
            batch_token,
            batch_map,
            batch_hsi,
            batch_targets,
        ) in loader:
            batch_token = batch_token.to(args.device)
            batch_map = batch_map.to(args.device)
            batch_hsi = batch_hsi.to(args.device)
            batch_targets = batch_targets.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_token, batch_map, batch_hsi)
            loss = criterion(logits, batch_targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch_targets)
            sample_count += len(batch_targets)
        scheduler.step()
        train_metrics, _, _ = evaluate(
            model,
            token_train,
            map_train,
            hsi_train,
            y_train_hard,
            args.device,
            class_values,
        )
        validation_metrics, _, _ = evaluate(
            model,
            token_validation,
            map_validation,
            hsi_validation,
            y_validation,
            args.device,
            class_values,
        )
        with torch.no_grad():
            validation_logits = model(
                torch.from_numpy(token_validation).to(args.device),
                torch.from_numpy(map_validation).to(args.device),
                torch.from_numpy(hsi_validation).to(args.device),
            )
            validation_loss = float(
                criterion(
                    validation_logits,
                    torch.from_numpy(y_validation_soft).to(args.device),
                ).item()
            )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(sample_count, 1),
            "val_loss": validation_loss,
            "train_accuracy": train_metrics["accuracy"],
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
                f"train_acc={row['train_accuracy']:.4f} "
                f"val_acc={row['val_accuracy']:.4f} "
                f"val_f1={row['val_macro_f1']:.4f}"
            )
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    train_metrics, train_predictions, _ = evaluate(
        model,
        token_train,
        map_train,
        hsi_train,
        y_train_hard,
        args.device,
        class_values,
    )
    validation_metrics, validation_predictions, validation_probabilities = (
        evaluate(
            model,
            token_validation,
            map_validation,
            hsi_validation,
            y_validation,
            args.device,
            class_values,
        )
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "architecture": "sambox_three_branch_mlp",
        "parameter_count": int(parameter_count),
        "token_dim": int(token_features.shape[1]),
        "feature_map_dim": int(feature_map_features.shape[1]),
        "hyperspectral_dim": int(hyperspectral_features.shape[1]),
        "num_classes": len(class_values),
        "class_values": class_values,
        "token_mean": token_standardizer.mean,
        "token_scale": token_standardizer.scale,
        "feature_map_mean": map_standardizer.mean,
        "feature_map_scale": map_standardizer.scale,
        "hsi_mean": hsi_standardizer.mean,
        "hsi_scale": hsi_standardizer.scale,
        "feature_clip": [-8.0, 8.0],
        "best_epoch": int(best_epoch),
    }
    torch.save(checkpoint, out_dir / "mlp_sambox.pt")
    with (out_dir / "predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "annotation_id",
                "mask_id",
                "tile_index",
                "true_category",
                "predicted_category",
                "confidence",
            ]
        )
        for index, prediction, probabilities in zip(
            validation_indices,
            validation_predictions,
            validation_probabilities,
        ):
            writer.writerow(
                [
                    int(index),
                    int(group_ids[index]),
                    int(mask_ids[index]),
                    int(tile_indices[index]),
                    int(category_values[index]),
                    int(class_values[int(prediction)]),
                    float(probabilities[int(prediction)]),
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
                "sample_index",
                "annotation_id",
                "mask_id",
                "tile_index",
                "split",
                "category",
            ]
        )
        for index in train_indices:
            writer.writerow(
                [
                    int(index),
                    int(group_ids[index]),
                    int(mask_ids[index]),
                    int(tile_indices[index]),
                    "train",
                    int(category_values[index]),
                ]
            )
        for index in validation_indices:
            writer.writerow(
                [
                    int(index),
                    int(group_ids[index]),
                    int(mask_ids[index]),
                    int(tile_indices[index]),
                    "validation",
                    int(category_values[index]),
                ]
            )
    with (out_dir / "group_split.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "category",
                "groups",
                "train_groups",
                "validation_groups",
                "samples",
                "validation_samples",
            ],
        )
        writer.writeheader()
        writer.writerows(split_rows)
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
            item = validation_metrics["per_class"][
                str(int(class_value))
            ]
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
        "architecture": "sambox_three_branch_mlp",
        "parameter_count": int(parameter_count),
        "samples": int(len(labels)),
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "train_groups": int(len(train_groups)),
        "validation_groups": int(len(validation_groups)),
        "token_dim": int(token_features.shape[1]),
        "feature_map_dim": int(feature_map_features.shape[1]),
        "hyperspectral_dim": int(hyperspectral_features.shape[1]),
        "class_values": class_values,
        "best_epoch": int(best_epoch),
        "actual_epochs": len(history),
        "train_metrics": train_metrics,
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
    curve_saved = save_curve(
        history,
        out_dir / "loss_accuracy.png",
    )
    print(
        json.dumps(
            {
                "parameter_count": int(parameter_count),
                "train_samples": int(len(train_indices)),
                "validation_samples": int(len(validation_indices)),
                "best_epoch": int(best_epoch),
                "actual_epochs": len(history),
                "train_accuracy": train_metrics["accuracy"],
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
