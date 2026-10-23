#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train field2 hyperspectral MLP with a grouped 20/80 split."""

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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=r"workspace1\field2_spectral\spectral_features.npz",
    )
    parser.add_argument(
        "--split-file",
        default=r"workspace7\field2\train20_predict80\split_assignments.csv",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace9_多光谱mlp",
    )
    parser.add_argument("--max-epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


class SpectralMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.45),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, num_classes),
        )

    def forward(self, features):
        return self.net(features)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.data)
    features = np.concatenate(
        [
            data["features_mean"].astype(np.float32),
            data["features_std"].astype(np.float32),
        ],
        axis=1,
    )
    category_values = data["labels"].astype(np.int64)
    group_ids = data["group_ids"].astype(np.int64)

    class_values = sorted(np.unique(category_values).tolist())
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in category_values],
        dtype=np.int64,
    )

    split_rows = list(
        csv.DictReader(open(args.split_file, encoding="utf-8"))
    )
    train_groups = {
        int(row["annotation_id"])
        for row in split_rows
        if row["split"] == "train"
    }
    validation_groups = {
        int(row["annotation_id"])
        for row in split_rows
        if row["split"] == "validation"
    }
    train_mask = np.asarray(
        [int(group) in train_groups for group in group_ids],
        dtype=bool,
    )
    validation_mask = np.asarray(
        [int(group) in validation_groups for group in group_ids],
        dtype=bool,
    )
    if not np.all(train_mask | validation_mask):
        raise ValueError("hyperspectral objects missing from split file")
    if np.any(train_mask & validation_mask):
        raise ValueError("train/validation object overlap")

    train_indices = np.where(train_mask)[0]
    validation_indices = np.where(validation_mask)[0]
    standardizer = Standardizer.fit(features[train_indices])
    x_train = standardizer.transform(features[train_indices])
    x_validation = standardizer.transform(features[validation_indices])
    y_train = labels[train_indices]
    y_validation = labels[validation_indices]

    print(
        f"train={len(train_indices)} ({len(train_groups)} objects), "
        f"validation={len(validation_indices)} ({len(validation_groups)} objects)"
    )

    model = SpectralMLP(features.shape[1], len(class_values)).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=8e-4,
        weight_decay=5e-3,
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
        batch_size=64,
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

        validation_metrics, _, _ = evaluate(
            model,
            x_validation,
            y_validation,
            args.device,
            class_values,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / max(sample_count, 1),
                "val_accuracy": validation_metrics["accuracy"],
                "val_balanced_accuracy": validation_metrics["balanced_accuracy"],
                "val_macro_f1": validation_metrics["macro_f1"],
            }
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
    train_metrics, train_predictions, _ = evaluate(
        model,
        x_train,
        y_train,
        args.device,
        class_values,
    )
    validation_metrics, validation_predictions, _ = evaluate(
        model,
        x_validation,
        y_validation,
        args.device,
        class_values,
    )

    checkpoint = {
        "state_dict": model.state_dict(),
        "input_dim": int(features.shape[1]),
        "num_classes": len(class_values),
        "class_values": class_values,
        "feature_mode": "hyperspectral_mean_std",
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "best_epoch": int(best_epoch),
        "split_method": "same grouped 20/80 object split",
    }
    torch.save(checkpoint, out_dir / "mlp_hyperspectral_20_80.pt")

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
                "true_category",
                "predicted_category",
            ]
        )
        for split_name, indices, predictions in [
            ("train", train_indices, train_predictions),
            ("validation", validation_indices, validation_predictions),
        ]:
            for index, prediction in zip(indices, predictions):
                writer.writerow(
                    [
                        int(index),
                        split_name,
                        int(group_ids[index]),
                        int(category_values[index]),
                        int(class_values[int(prediction)]),
                    ]
                )

    with (out_dir / "split_assignments.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["sample_index", "annotation_id", "split", "category"]
        )
        for index in train_indices:
            writer.writerow(
                [
                    int(index),
                    int(group_ids[index]),
                    "train",
                    int(category_values[index]),
                ]
            )
        for index in validation_indices:
            writer.writerow(
                [
                    int(index),
                    int(group_ids[index]),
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
            ["split", "category", "precision", "recall", "f1", "support"]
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
        "samples": int(len(labels)),
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "train_objects": int(len(train_groups)),
        "validation_objects": int(len(validation_groups)),
        "class_values": class_values,
        "bands": 72,
        "input_dim": int(features.shape[1]),
        "best_epoch": int(best_epoch),
        "actual_epochs": len(history),
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "train_class_counts": {
            str(int(value)): int((category_values[train_indices] == value).sum())
            for value in class_values
        },
        "validation_class_counts": {
            str(int(value)): int((category_values[validation_indices] == value).sum())
            for value in class_values
        },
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
        np.asarray(train_metrics["confusion_matrix"]),
        class_values,
        out_dir / "train_confusion_matrix.png",
    )
    save_confusion_matrix(
        np.asarray(validation_metrics["confusion_matrix"]),
        class_values,
        out_dir / "validation_confusion_matrix.png",
    )

    print(
        json.dumps(
            {
                "train_samples": len(train_indices),
                "validation_samples": len(validation_indices),
                "best_epoch": int(best_epoch),
                "train_accuracy": round(train_metrics["accuracy"], 4),
                "train_balanced_accuracy": round(
                    train_metrics["balanced_accuracy"], 4
                ),
                "train_macro_f1": round(train_metrics["macro_f1"], 4),
                "validation_accuracy": round(
                    validation_metrics["accuracy"], 4
                ),
                "validation_balanced_accuracy": round(
                    validation_metrics["balanced_accuracy"], 4
                ),
                "validation_macro_f1": round(
                    validation_metrics["macro_f1"], 4
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
