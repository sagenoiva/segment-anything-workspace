#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train field2 SAM + hyperspectral MLP with a labeled-mask 80/20 split."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_field2_mlp import (
    Standardizer,
    class_weights,
    multiclass_metrics,
    save_confusion_matrix,
)


DEFAULT_DATA = (
    r"workspace10-final\hsi_sam_masks_80_20\mask_features.npz"
)
DEFAULT_OUT_DIR = r"workspace10-final\hsi_sam_masks_80_20"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
    )
    return parser.parse_args()


class CombinedMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, num_classes),
        )

    def forward(self, features):
        return self.net(features)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_mask_split(category_values, validation_fraction, seed):
    rng = np.random.RandomState(seed)
    train_indices = []
    validation_indices = []
    split_rows = []
    for category in sorted(np.unique(category_values).tolist()):
        indices = np.where(category_values == category)[0]
        rng.shuffle(indices)
        validation_count = int(round(len(indices) * validation_fraction))
        if len(indices) > 1:
            validation_count = max(
                1,
                min(len(indices) - 1, validation_count),
            )
        else:
            validation_count = 0
        train_count = len(indices) - validation_count
        train_indices.extend(indices[:train_count].tolist())
        validation_indices.extend(
            indices[train_count:].tolist()
        )
        split_rows.append(
            {
                "category": int(category),
                "samples": int(len(indices)),
                "train_samples": int(train_count),
                "validation_samples": int(validation_count),
            }
        )
    return (
        np.asarray(sorted(train_indices), dtype=np.int64),
        np.asarray(sorted(validation_indices), dtype=np.int64),
        split_rows,
    )


def evaluate(model, features, labels, device, class_values):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(features).to(device))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        loss = nn.functional.cross_entropy(
            logits,
            torch.from_numpy(labels).to(device),
        ).item()
    predictions = probabilities.argmax(axis=1)
    return (
        multiclass_metrics(labels, predictions, class_values),
        predictions,
        probabilities,
        float(loss),
    )


def plot_history(history, out_path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(
        epochs,
        [row["train_loss"] for row in history],
        label="train loss",
    )
    axes[0].plot(
        epochs,
        [row["val_loss"] for row in history],
        label="validation loss",
    )
    axes[0].set_ylabel("Cross-entropy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(
        epochs,
        [row["val_accuracy"] for row in history],
        label="validation accuracy",
    )
    axes[1].plot(
        epochs,
        [row["val_balanced_accuracy"] for row in history],
        label="validation balanced accuracy",
    )
    axes[1].plot(
        epochs,
        [row["val_macro_f1"] for row in history],
        label="validation macro-F1",
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out_path, dpi=160)
    plt.close(figure)
    return True


def main():
    args = parse_args()
    set_seed(args.seed)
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

    train_indices, validation_indices, class_split_rows = (
        stratified_mask_split(
            category_values,
            args.validation_fraction,
            args.seed,
        )
    )
    if np.intersect1d(train_indices, validation_indices).size:
        raise ValueError("sample-level train/validation overlap")
    if not len(train_indices) or not len(validation_indices):
        raise ValueError("empty train or validation split")

    standardizer = Standardizer.fit(features[train_indices])
    x_train = standardizer.transform(features[train_indices])
    x_validation = standardizer.transform(features[validation_indices])
    y_train = labels[train_indices]
    y_validation = labels[validation_indices]

    train_class_counts = {
        str(int(value)): int((category_values[train_indices] == value).sum())
        for value in class_values
    }
    validation_class_counts = {
        str(int(value)): int(
            (category_values[validation_indices] == value).sum()
        )
        for value in class_values
    }
    print(
        f"train samples={len(train_indices)}, "
        f"validation samples={len(validation_indices)}, "
        f"input_dim={features.shape[1]}"
    )
    print("train classes", train_class_counts)
    print("validation classes", validation_class_counts)

    model = CombinedMLP(features.shape[1], len(class_values)).to(
        args.device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=8e-4,
        weight_decay=4e-3,
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(
            y_train,
            len(class_values),
            args.device,
            power=0.5,
            cap=5.0,
        ),
        label_smoothing=0.05,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(y_train),
        ),
        batch_size=128,
        shuffle=True,
        generator=generator,
    )

    history = []
    best_state = None
    best_score = -1.0
    best_epoch = 0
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
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch_labels)
            sample_count += len(batch_labels)

        validation_metrics, _, _, validation_loss = evaluate(
            model,
            x_validation,
            y_validation,
            args.device,
            class_values,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(sample_count, 1),
            "val_loss": validation_loss,
            "val_accuracy": validation_metrics["accuracy"],
            "val_balanced_accuracy": validation_metrics[
                "balanced_accuracy"
            ],
            "val_macro_f1": validation_metrics["macro_f1"],
        }
        history.append(row)
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch={epoch} train_loss={row['train_loss']:.4f} "
                f"val_loss={row['val_loss']:.4f} "
                f"val_acc={row['val_accuracy']:.4f} "
                f"val_bal_acc={row['val_balanced_accuracy']:.4f} "
                f"val_f1={row['val_macro_f1']:.4f}"
            )
        score = validation_metrics["macro_f1"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break

    model.load_state_dict(best_state)
    train_metrics, train_predictions, train_probabilities, train_loss = (
        evaluate(
            model,
            x_train,
            y_train,
            args.device,
            class_values,
        )
    )
    (
        validation_metrics,
        validation_predictions,
        validation_probabilities,
        validation_loss,
    ) = evaluate(
        model,
        x_validation,
        y_validation,
        args.device,
        class_values,
    )

    checkpoint = {
        "state_dict": model.state_dict(),
        "input_dim": int(features.shape[1]),
        "sam_dim": 512,
        "hyperspectral_dim": 144,
        "num_classes": len(class_values),
        "class_values": class_values,
        "feature_mode": "SAM mean+max plus hyperspectral mean+std",
        "split_strategy": (
            "stratified labeled SAM masks, 80/20"
        ),
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "best_epoch": int(best_epoch),
    }
    torch.save(checkpoint, out_dir / "mlp_sam_hsi_80_20.pt")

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
                "annotation_id",
                "mask_id",
                "tile_index",
                "true_category",
                "predicted_category",
                "confidence",
            ]
        )
        for split_name, indices, predictions, probabilities in [
            (
                "train",
                train_indices,
                train_predictions,
                train_probabilities,
            ),
            (
                "validation",
                validation_indices,
                validation_predictions,
                validation_probabilities,
            ),
        ]:
            for index, prediction, probability in zip(
                indices,
                predictions,
                probabilities,
            ):
                writer.writerow(
                    [
                        int(index),
                        split_name,
                        int(group_ids[index]),
                        int(mask_ids[index]),
                        int(tile_indices[index]),
                        int(category_values[index]),
                        int(class_values[int(prediction)]),
                        float(probability[int(prediction)]),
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

    with (out_dir / "class_split.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "category",
                "samples",
                "train_samples",
                "validation_samples",
            ]
        )
        for row in class_split_rows:
            writer.writerow(
                [
                    row["category"],
                    row["samples"],
                    row["train_samples"],
                    row["validation_samples"],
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
                "split",
                "category",
                "precision",
                "recall",
                "f1",
                "support",
            ]
        )
        for split_name, metrics in [
            ("train", train_metrics),
            ("validation", validation_metrics),
        ]:
            for class_value in class_values:
                item = metrics["per_class"][str(int(class_value))]
                writer.writerow(
                    [
                        split_name,
                        int(class_value),
                        item["precision"],
                        item["recall"],
                        item["f1"],
                        item["support"],
                    ]
                )

    report = {
        "source_data": str(Path(args.data).resolve()),
        "feature_dim": int(features.shape[1]),
        "sam_dim": 512,
        "hyperspectral_dim": 144,
        "samples": int(len(labels)),
        "annotation_groups": int(len(np.unique(group_ids))),
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "split_strategy": "stratified labeled SAM masks, 80/20",
        "class_values": class_values,
        "best_epoch": int(best_epoch),
        "actual_epochs": len(history),
        "best_validation_macro_f1": float(best_score),
        "train_loss": float(train_loss),
        "validation_loss": float(validation_loss),
        "train_class_counts": train_class_counts,
        "validation_class_counts": validation_class_counts,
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
    class_mapping = {
        str(index): int(value)
        for index, value in enumerate(class_values)
    }
    (out_dir / "class_mapping.json").write_text(
        json.dumps(class_mapping, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_confusion_matrix(
        np.asarray(train_metrics["confusion_matrix"]),
        class_values,
        out_dir / "train_confusion_matrix.png",
    )
    save_confusion_matrix(
        np.asarray(validation_metrics["confusion_matrix"]),
        class_values,
        out_dir / "validation_confusion_matrix.png",
    )
    history_plot_saved = plot_history(
        history,
        out_dir / "loss_accuracy.png",
    )

    readme = (
        "# Field2 SAM + hyperspectral MLP\n\n"
        f"- Samples (labeled AMG masks): {len(labels)}\n"
        f"- Train: {len(train_indices)} masks\n"
        f"- Validation: {len(validation_indices)} masks\n"
        "- Split: category-stratified labeled SAM masks, 80/20\n"
        "- Features: SAM mean+max (512), hyperspectral mean+std (144)\n"
        f"- Best epoch: {best_epoch}\n"
        f"- Validation accuracy: {validation_metrics['accuracy']:.4f}\n"
        "- Validation balanced accuracy: "
        f"{validation_metrics['balanced_accuracy']:.4f}\n"
        f"- Validation macro-F1: {validation_metrics['macro_f1']:.4f}\n"
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    print(
        json.dumps(
            {
                "samples": int(len(labels)),
                "train_samples": int(len(train_indices)),
                "validation_samples": int(len(validation_indices)),
                "best_epoch": int(best_epoch),
                "actual_epochs": len(history),
                "train_accuracy": round(
                    train_metrics["accuracy"],
                    4,
                ),
                "validation_accuracy": round(
                    validation_metrics["accuracy"],
                    4,
                ),
                "validation_balanced_accuracy": round(
                    validation_metrics["balanced_accuracy"],
                    4,
                ),
                "validation_macro_f1": round(
                    validation_metrics["macro_f1"],
                    4,
                ),
                "history_plot": history_plot_saved,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
