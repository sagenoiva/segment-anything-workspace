#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train a larger dual-branch SAM + hyperspectral classifier."""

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
    RobustFocalDiceLoss,
    class_weights,
    grouped_stratified_split,
    set_seed,
)
from train_field2_mlp import (
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)


class BranchEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        dropout1,
        dropout2,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout1),
            nn.Linear(hidden_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout2),
        )

    def forward(self, features):
        return self.net(features)


class DualBranchMLP(nn.Module):
    def __init__(
        self,
        num_classes=11,
        sam_dim=512,
        hsi_dim=144,
    ):
        super().__init__()
        self.sam_dim = sam_dim
        self.hsi_dim = hsi_dim
        self.sam_branch = BranchEncoder(
            sam_dim,
            512,
            384,
            dropout1=0.50,
            dropout2=0.35,
        )
        self.hsi_branch = BranchEncoder(
            hsi_dim,
            256,
            192,
            dropout1=0.40,
            dropout2=0.30,
        )
        fused_dim = 384 + 192
        self.gate = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, num_classes),
        )

    def forward(self, features):
        sam = self.sam_branch(features[:, : self.sam_dim])
        hsi = self.hsi_branch(features[:, self.sam_dim :])
        fused = torch.cat([sam, hsi], dim=1)
        fused = fused * self.gate(fused)
        return self.head(fused)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=(
            r"workspace13_train_test"
            r"\train_dataset\mask_features.npz"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace13_train_test\improved_capacity\model",
    )
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=55)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--sam-dim", type=int, default=512)
    parser.add_argument("--hsi-dim", type=int, default=144)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def evaluate(model, features, labels, device, class_values):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(features).to(device))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    predictions = probabilities.argmax(axis=1)
    return (
        multiclass_metrics(labels, predictions, class_values),
        predictions,
        probabilities,
    )


def save_history_plot(history, out_path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history])
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Epoch")
    axes[1].plot(
        epochs,
        [row["val_accuracy"] for row in history],
        label="accuracy",
    )
    axes[1].plot(
        epochs,
        [row["val_balanced_accuracy"] for row in history],
        label="balanced accuracy",
    )
    axes[1].plot(
        epochs,
        [row["val_macro_f1"] for row in history],
        label="macro-F1",
    )
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Validation metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out_path, dpi=160)
    plt.close(figure)
    return True


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.data)
    features = data["features"].astype(np.float32)
    category_values = data["labels"].astype(np.int64)
    group_ids = data["group_ids"].astype(np.int64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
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
    standardizer = Standardizer.fit(features[train_indices])
    x_train = np.clip(
        standardizer.transform(features[train_indices]),
        -8.0,
        8.0,
    )
    x_validation = np.clip(
        standardizer.transform(features[validation_indices]),
        -8.0,
        8.0,
    )
    y_train = labels[train_indices]
    y_validation = labels[validation_indices]

    set_seed(args.seed)
    model = DualBranchMLP(
        len(class_values),
        sam_dim=args.sam_dim,
        hsi_dim=args.hsi_dim,
    ).to(args.device)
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
        y_train,
        len(class_values),
        power=0.70,
        cap=6.0,
    )
    focal_alpha = torch.sqrt(weights)
    focal_alpha /= focal_alpha.mean()
    criterion = RobustFocalDiceLoss(
        class_weights=weights,
        focal_alpha=focal_alpha,
    ).to(args.device)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(y_train),
        ),
        batch_size=96,
        shuffle=True,
        generator=generator,
    )
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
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
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(args.device)
            batch_labels = batch_labels.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch_labels)
            sample_count += len(batch_labels)
        scheduler.step()
        metrics, _, _ = evaluate(
            model,
            x_validation,
            y_validation,
            args.device,
            class_values,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(sample_count, 1),
            "val_accuracy": metrics["accuracy"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "learning_rate": scheduler.get_last_lr()[0],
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
        if epoch == 1 or epoch % 20 == 0:
            print(
                f"epoch={epoch} loss={row['train_loss']:.4f} "
                f"val_acc={row['val_accuracy']:.4f} "
                f"val_bal={row['val_balanced_accuracy']:.4f} "
                f"val_f1={row['val_macro_f1']:.4f}"
            )
        if stale >= args.patience:
            break

    model.load_state_dict(best_state)
    metrics, predictions, probabilities = evaluate(
        model,
        x_validation,
        y_validation,
        args.device,
        class_values,
    )
    checkpoint = {
        "state_dict": model.state_dict(),
        "architecture": "dual_branch_gated_mlp",
        "parameter_count": int(parameter_count),
        "input_dim": int(features.shape[1]),
        "sam_dim": int(args.sam_dim),
        "hyperspectral_dim": int(args.hsi_dim),
        "num_classes": len(class_values),
        "class_values": class_values,
        "loss_variant": "robust_focal_dice",
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "feature_clip": [-8.0, 8.0],
        "best_epoch": int(best_epoch),
    }
    torch.save(checkpoint, out_dir / "mlp_sam_hsi_dual_branch.pt")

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
        for index, prediction, probability in zip(
            validation_indices,
            predictions,
            probabilities,
        ):
            writer.writerow(
                [
                    int(index),
                    int(group_ids[index]),
                    int(mask_ids[index]),
                    int(tile_indices[index]),
                    int(category_values[index]),
                    int(class_values[int(prediction)]),
                    float(probability[int(prediction)]),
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
    report = {
        "architecture": "dual_branch_gated_mlp",
        "parameter_count": int(parameter_count),
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "train_groups": int(len(train_groups)),
        "validation_groups": int(len(validation_groups)),
        "best_epoch": int(best_epoch),
        "actual_epochs": len(history),
        "class_values": class_values,
        "validation_metrics": metrics,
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
        np.asarray(metrics["confusion_matrix"]),
        class_values,
        out_dir / "validation_confusion_matrix.png",
    )
    plot_saved = save_history_plot(
        history,
        out_dir / "training_curve.png",
    )
    print(
        json.dumps(
            {
                "parameter_count": int(parameter_count),
                "best_epoch": int(best_epoch),
                "actual_epochs": len(history),
                "validation_accuracy": metrics["accuracy"],
                "validation_balanced_accuracy": metrics[
                    "balanced_accuracy"
                ],
                "validation_macro_f1": metrics["macro_f1"],
                "plot_saved": plot_saved,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
