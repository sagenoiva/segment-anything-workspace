#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train an SLCA-style multi-level SAM and hyperspectral classifier."""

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
    grouped_stratified_split,
    set_seed,
)
from train_field2_mlp import (
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


SOURCE_NAMES = (
    "patch",
    "block01",
    "block08",
    "block16",
    "block24",
    "block32",
    "neck",
    "hyperspectral",
)
SAM_SOURCE_NAMES = SOURCE_NAMES[:-1]


class SourceProjector(nn.Module):
    def __init__(self, input_dim, token_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, token_dim, bias=False),
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, features):
        return self.net(features)


class SLCAMultiLevelFusion(nn.Module):
    """Local source gating + channel attention + source self-attention."""

    def __init__(
        self,
        source_dims,
        num_classes,
        token_dim=128,
        num_heads=4,
        hsi_mode="separate",
    ):
        super().__init__()
        self.source_names = SOURCE_NAMES
        self.source_dims = tuple(int(value) for value in source_dims)
        self.token_dim = int(token_dim)
        self.hsi_mode = hsi_mode
        sam_source_count = len(source_dims) - 1
        self.projectors = nn.ModuleList(
            [
                SourceProjector(
                    input_dim,
                    token_dim,
                    dropout=0.30,
                )
                for index, input_dim in enumerate(source_dims[:-1])
            ]
        )
        self.source_embedding = nn.Parameter(
            torch.zeros(1, sam_source_count, token_dim)
        )
        self.source_norm = nn.LayerNorm(token_dim)
        self.local_mixer = nn.Conv1d(
            token_dim,
            token_dim,
            kernel_size=3,
            padding=1,
        )
        self.channel_attention = nn.Sequential(
            nn.Linear(token_dim, token_dim // 4),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(token_dim // 4, token_dim),
        )
        self.cross_source_attention = nn.MultiheadAttention(
            token_dim,
            num_heads=num_heads,
            dropout=0.10,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(token_dim)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(token_dim * 2, token_dim),
        )
        self.ffn_norm = nn.LayerNorm(token_dim)
        self.pool_score = nn.Linear(token_dim, 1)
        self.hsi_branch = (
            nn.Sequential(
                nn.Linear(source_dims[-1], 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(256, token_dim),
                nn.GELU(),
                nn.Dropout(0.25),
            )
            if hsi_mode == "separate"
            else None
        )
        fusion_dim = token_dim * 2
        if hsi_mode == "separate":
            fusion_dim += token_dim
        self.fusion_gate = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def split_sources(self, features):
        outputs = []
        start = 0
        for dim in self.source_dims:
            outputs.append(features[:, start : start + dim])
            start += dim
        if start != features.shape[1]:
            raise ValueError(
                f"source dimensions sum to {start}, "
                f"features have {features.shape[1]}"
            )
        return outputs

    def encode(self, features):
        sources = self.split_sources(features)
        sam_sources = sources[:-1]
        hsi_source = sources[-1]
        tokens = torch.stack(
            [
                projector(source)
                for projector, source in zip(
                    self.projectors,
                    sam_sources,
                )
            ],
            dim=1,
        )
        tokens = tokens + self.source_embedding[:, : tokens.shape[1]]

        normalized = self.source_norm(tokens)
        local = torch.sigmoid(
            self.local_mixer(normalized.transpose(1, 2)).transpose(1, 2)
        )
        channel = torch.sigmoid(
            self.channel_attention(normalized.mean(dim=1))
        ).unsqueeze(1)
        tokens = tokens + tokens * (local + channel)

        attended, _ = self.cross_source_attention(
            self.attn_norm(tokens),
            self.attn_norm(tokens),
            self.attn_norm(tokens),
            need_weights=False,
        )
        tokens = tokens + attended
        tokens = tokens + self.ffn(self.ffn_norm(tokens))

        score = self.pool_score(tokens).squeeze(-1)
        weights = torch.softmax(score, dim=1)
        weighted = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        mean = tokens.mean(dim=1)
        fused = [weighted, mean]
        if self.hsi_mode == "separate":
            fused.append(self.hsi_branch(hsi_source))
        fused = torch.cat(fused, dim=1)
        fused = fused * self.fusion_gate(fused)
        return fused, weights

    def forward(self, features):
        fused, weights = self.encode(features)
        return self.head(fused), weights


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=(
            r"workspace21_sam_multilevel"
            r"\train_features\multilevel_features.npz"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace21_sam_multilevel\model",
    )
    parser.add_argument("--max-epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--token-dim", type=int, default=128)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument(
        "--hsi-mode",
        choices=["separate", "none"],
        default="separate",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def source_dims_from_summary(data_path):
    summary_path = Path(data_path).with_suffix(".json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    dims = summary["level_dims"]
    source_dims = [
        dims[f"{name}_mean"] + dims[f"{name}_max"]
        for name in SOURCE_NAMES[:-1]
    ]
    source_dims.append(dims["hsi_mean"] + dims["hsi_std"])
    return source_dims


def evaluate(model, features, labels, device, class_values):
    model.eval()
    probabilities_all = []
    attention_all = []
    with torch.no_grad():
        for start in range(0, len(features), 256):
            batch = torch.from_numpy(
                features[start : start + 256]
            ).to(device)
            logits, attention = model(batch)
            probabilities_all.append(
                torch.softmax(logits, dim=1).cpu().numpy()
            )
            attention_all.append(attention.cpu().numpy())
    probabilities = np.concatenate(probabilities_all)
    attention = np.concatenate(attention_all)
    predictions = probabilities.argmax(axis=1)
    metrics = multiclass_metrics(labels, predictions, class_values)
    return metrics, predictions, probabilities, attention


def save_training_curve(history, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history])
    axes[0].set_title("SLCA training loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.25)
    axes[1].plot(epochs, [row["val_accuracy"] for row in history])
    axes[1].plot(
        epochs,
        [row["val_balanced_accuracy"] for row in history],
    )
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history])
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Validation metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend(["accuracy", "balanced accuracy", "macro-F1"])
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    data_path = Path(args.data)
    data = np.load(data_path)
    features = data["features"].astype(np.float32)
    category_values = data["labels"].astype(np.int64)
    group_ids = data["group_ids"].astype(np.int64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    soft_labels = data["soft_labels"].astype(np.float32)
    class_values = [
        int(value) for value in data["class_values"].tolist()
    ]
    source_dims = source_dims_from_summary(data_path)
    if sum(source_dims) != features.shape[1]:
        raise ValueError(
            f"source dimensions {source_dims} do not sum to "
            f"{features.shape[1]}"
        )

    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in category_values],
        dtype=np.int64,
    )
    if soft_labels.shape != (len(labels), len(class_values)):
        raise ValueError("soft-label shape does not match class count")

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
    if np.intersect1d(train_indices, validation_indices).size:
        raise ValueError("train/validation group overlap")

    standardizer = Standardizer.fit(features[train_indices])
    x_train = np.clip(
        standardizer.transform(features[train_indices]),
        -8.0,
        8.0,
    ).astype(np.float32)
    x_validation = np.clip(
        standardizer.transform(features[validation_indices]),
        -8.0,
        8.0,
    ).astype(np.float32)
    y_train_soft = soft_labels[train_indices]
    y_train_hard = labels[train_indices]
    y_validation = labels[validation_indices]

    model = SLCAMultiLevelFusion(
        source_dims=source_dims,
        num_classes=len(class_values),
        token_dim=args.token_dim,
        hsi_mode=args.hsi_mode,
    ).to(device)
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1.5e-2,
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
    ).to(device)
    train_indices_tensor = torch.arange(len(x_train))
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(y_train_soft),
            torch.from_numpy(y_train_hard),
            train_indices_tensor,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    print(
        f"parameters={parameter_count}, train={len(train_indices)}, "
        f"validation={len(validation_indices)}, "
        f"feature_dim={features.shape[1]}, sources={source_dims}"
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_state = None
    best_epoch = 0
    best_score = (-1.0, -1.0)
    best_train_loss = float("inf")
    stale = 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for batch_x, batch_soft, _, _ in loader:
            batch_x = batch_x.to(device)
            batch_soft = batch_soft.to(device)
            if args.mixup_alpha > 0:
                lam = float(
                    np.random.beta(
                        args.mixup_alpha,
                        args.mixup_alpha,
                    )
                )
                permutation = torch.randperm(
                    len(batch_x),
                    device=device,
                )
                batch_x = (
                    lam * batch_x + (1.0 - lam) * batch_x[permutation]
                )
                batch_soft = (
                    lam * batch_soft
                    + (1.0 - lam) * batch_soft[permutation]
                )
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(batch_x)
            loss = criterion(logits, batch_soft)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch_x)
            sample_count += len(batch_x)
        scheduler.step()
        metrics, _, _, attention = evaluate(
            model,
            x_validation,
            y_validation,
            device,
            class_values,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(sample_count, 1),
            "val_accuracy": metrics["accuracy"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "attention": {
                name: float(value)
                for name, value in zip(
                    SAM_SOURCE_NAMES,
                    attention.mean(axis=0),
                )
            },
        }
        history.append(row)
        score = (metrics["macro_f1"], metrics["balanced_accuracy"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_train_loss = row["train_loss"]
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
    metrics, predictions, probabilities, attention = evaluate(
        model,
        x_validation,
        y_validation,
        device,
        class_values,
    )
    predicted_categories = np.asarray(
        [class_values[int(index)] for index in predictions],
        dtype=np.int64,
    )
    validation_categories = category_values[validation_indices]
    confidence = probabilities[np.arange(len(predictions)), predictions]

    checkpoint = {
        "state_dict": model.state_dict(),
        "architecture": "slca_multilevel_sam_hsi",
        "source_names": list(SOURCE_NAMES),
        "source_dims": source_dims,
        "num_classes": len(class_values),
        "class_values": class_values,
        "parameter_count": parameter_count,
        "token_dim": args.token_dim,
        "hsi_mode": args.hsi_mode,
        "mixup_alpha": args.mixup_alpha,
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "feature_clip": [-8.0, 8.0],
        "best_epoch": best_epoch,
    }
    torch.save(checkpoint, out_dir / "slca_multilevel.pt")

    with (out_dir / "split_assignments.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "split",
                "tile_index",
                "mask_id",
                "group_id",
                "category",
            ]
        )
        train_set = set(train_indices.tolist())
        for index in range(len(labels)):
            writer.writerow(
                [
                    index,
                    "training" if index in train_set else "validation",
                    int(tile_indices[index]),
                    int(mask_ids[index]),
                    int(group_ids[index]),
                    int(category_values[index]),
                ]
            )

    with (out_dir / "predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "split",
                "tile_index",
                "mask_id",
                "true_category",
                "predicted_category",
                "confidence",
                *[f"attention_{name}" for name in SAM_SOURCE_NAMES],
            ]
        )
        for position, sample_index in enumerate(validation_indices):
            writer.writerow(
                [
                    int(sample_index),
                    "validation",
                    int(tile_indices[sample_index]),
                    int(mask_ids[sample_index]),
                    int(validation_categories[position]),
                    int(predicted_categories[position]),
                    float(confidence[position]),
                    *[
                        float(value)
                        for value in attention[position]
                    ],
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
        for index, class_value in enumerate(class_values):
            item = metrics["per_class"][str(class_value)]
            writer.writerow(
                [
                    class_value,
                    item["precision"],
                    item["recall"],
                    item["f1"],
                    item["support"],
                ]
            )

    save_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        class_values,
        out_dir / "validation_confusion_matrix.png",
    )
    save_training_curve(history, out_dir / "loss_accuracy.png")
    (out_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    mean_attention = {
        name: float(value)
        for name, value in zip(SAM_SOURCE_NAMES, attention.mean(axis=0))
    }
    details = {
        "architecture": "slca_multilevel_sam_hsi",
        "source_names": list(SOURCE_NAMES),
        "source_dims": source_dims,
        "feature_dim": int(features.shape[1]),
        "parameters": int(parameter_count),
        "training_masks": int(len(train_indices)),
        "validation_masks": int(len(validation_indices)),
        "training_groups": int(len(train_groups)),
        "validation_groups": int(len(validation_groups)),
        "split_rows": split_rows,
        "best_epoch": int(best_epoch),
        "actual_epochs": int(len(history)),
        "best_train_loss": float(best_train_loss),
        "validation_metrics": metrics,
        "mean_source_attention": mean_attention,
        "hsi_mode": args.hsi_mode,
        "mixup_alpha": args.mixup_alpha,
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
                "validation_accuracy": round(metrics["accuracy"], 6),
                "validation_balanced_accuracy": round(
                    metrics["balanced_accuracy"],
                    6,
                ),
                "validation_macro_f1": round(metrics["macro_f1"], 6),
                "mean_source_attention": mean_attention,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
