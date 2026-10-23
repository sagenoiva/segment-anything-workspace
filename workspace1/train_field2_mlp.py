#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train a multiclass field2 MLP with an 80/20 stratified split."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=r"workspace1\field2\mask_features.npz",
    )
    parser.add_argument("--out-dir", default=r"workspace7\field2")
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--weight-power", type=float, default=0.5)
    parser.add_argument("--weight-cap", type=float, default=5.0)
    parser.add_argument("--run-name", default="mlp_field2_80_20")
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


class Field2MLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, features):
        return self.net(features)


def stratified_split(labels, seed):
    rng = np.random.RandomState(seed)
    train_indices = []
    val_indices = []
    for label in np.unique(labels):
        indices = np.where(labels == label)[0]
        rng.shuffle(indices)
        val_count = int(round(len(indices) * 0.20))
        val_indices.extend(indices[:val_count].tolist())
        train_indices.extend(indices[val_count:].tolist())
    return (
        np.asarray(sorted(train_indices), dtype=np.int64),
        np.asarray(sorted(val_indices), dtype=np.int64),
    )


def class_weights(labels, num_classes, device, power, cap):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    weights = 1.0 / np.power(np.maximum(counts, 1.0), power)
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.5, cap)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def multiclass_metrics(labels, predictions, class_values):
    num_classes = len(class_values)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, prediction in zip(labels, predictions):
        confusion[int(target), int(prediction)] += 1

    per_class = {}
    recalls = []
    f1_scores = []
    for index, class_value in enumerate(class_values):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum() - tp)
        fn = int(confusion[index, :].sum() - tp)
        support = int(confusion[index, :].sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        per_class[str(int(class_value))] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": support,
        }
        if support > 0:
            recalls.append(recall)
            f1_scores.append(f1)

    return {
        "accuracy": float((labels == predictions).mean()),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def evaluate(model, features, labels, device, class_values):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(features).to(device))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    predictions = probabilities.argmax(axis=1)
    return multiclass_metrics(labels, predictions, class_values), predictions, probabilities


def save_confusion_matrix(confusion, class_values, path):
    size = 900
    margin = 120
    cell = (size - margin) // len(class_values)
    canvas = Image.new("RGB", (size + 40, size + 80), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(
        str(Path(r"C:\Windows\Fonts\segoeui.ttf")),
        15,
    )
    maximum = max(1, int(confusion.max()))
    for row in range(len(class_values)):
        for col in range(len(class_values)):
            value = int(confusion[row, col])
            intensity = int(245 - 190 * value / maximum)
            x0 = margin + col * cell
            y0 = margin + row * cell
            draw.rectangle(
                (x0, y0, x0 + cell - 1, y0 + cell - 1),
                fill=(intensity, intensity, 255),
                outline=(210, 210, 210),
            )
            if value:
                draw.text(
                    (x0 + cell // 3, y0 + cell // 3),
                    str(value),
                    font=font,
                    fill=(20, 20, 20),
                )
    for index, class_value in enumerate(class_values):
        x = margin + index * cell + cell // 3
        y = margin + index * cell + cell // 3
        draw.text((x, 60), f"c{class_value}", font=font, fill=(20, 20, 20))
        draw.text((18, y), f"c{class_value}", font=font, fill=(20, 20, 20))
    draw.text((margin, 20), "predicted", font=font, fill=(20, 20, 20))
    draw.text((18, 40), "true", font=font, fill=(20, 20, 20))
    canvas.save(path)


def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.data)
    features = np.concatenate(
        [
            data["features_mean"].astype(np.float32),
            data["features_max"].astype(np.float32),
        ],
        axis=1,
    )
    category_values = np.asarray(
        [int(value) for value in data["labels"]],
        dtype=np.int64,
    )
    class_values = sorted(np.unique(category_values).tolist())
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in category_values],
        dtype=np.int64,
    )

    train_indices, val_indices = stratified_split(labels, args.seed)
    standardizer = Standardizer.fit(features[train_indices])
    x_train = standardizer.transform(features[train_indices])
    x_val = standardizer.transform(features[val_indices])
    y_train = labels[train_indices]
    y_val = labels[val_indices]

    print(
        f"train={len(train_indices)}, validation={len(val_indices)}, "
        f"classes={class_values}, input_dim={features.shape[1]}"
    )

    model = Field2MLP(features.shape[1], len(class_values)).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=2e-3,
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(
            y_train,
            len(class_values),
            args.device,
            args.weight_power,
            args.weight_cap,
        )
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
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
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(args.device)
            batch_labels = batch_labels.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch_labels)
            sample_count += len(batch_labels)

        metrics, _, _ = evaluate(
            model,
            x_val,
            y_val,
            args.device,
            class_values,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(sample_count, 1),
            "val_accuracy": metrics["accuracy"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "val_macro_f1": metrics["macro_f1"],
        }
        history.append(row)
        score = metrics["macro_f1"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    val_metrics, val_predictions, val_probabilities = evaluate(
        model,
        x_val,
        y_val,
        args.device,
        class_values,
    )

    checkpoint = {
        "state_dict": model.state_dict(),
        "input_dim": int(features.shape[1]),
        "num_classes": len(class_values),
        "class_values": class_values,
        "feature_mode": "mean_max",
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "best_epoch": int(best_epoch),
        "category_field_note": "FieldID / Label_id / Label_ID",
    }
    torch.save(checkpoint, out_dir / f"{args.run_name}.pt")

    with (out_dir / "validation_predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "true_category",
                "predicted_category",
            ]
        )
        for index, prediction in zip(val_indices, val_predictions):
            writer.writerow(
                [
                    int(index),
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
        writer.writerow(["sample_index", "split", "category"])
        for index in train_indices:
            writer.writerow([int(index), "train", int(category_values[index])])
        for index in val_indices:
            writer.writerow([int(index), "validation", int(category_values[index])])

    with (out_dir / "per_class_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "precision", "recall", "f1", "support"])
        for class_value in class_values:
            item = val_metrics["per_class"][str(int(class_value))]
            writer.writerow(
                [
                    class_value,
                    item["precision"],
                    item["recall"],
                    item["f1"],
                    item["support"],
                ]
            )

    report = {
        "samples": int(len(labels)),
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(val_indices)),
        "class_values": class_values,
        "feature_mode": "mean_max",
        "weight_power": args.weight_power,
        "weight_cap": args.weight_cap,
        "input_dim": int(features.shape[1]),
        "best_epoch": int(best_epoch),
        "actual_epochs": len(history),
        "train_class_counts": {
            str(int(value)): int((category_values[train_indices] == value).sum())
            for value in class_values
        },
        "validation_class_counts": {
            str(int(value)): int((category_values[val_indices] == value).sum())
            for value in class_values
        },
        "validation_metrics": val_metrics,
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
        np.asarray(val_metrics["confusion_matrix"]),
        class_values,
        out_dir / "confusion_matrix.png",
    )

    print(
        json.dumps(
            {
                "samples": report["samples"],
                "train": report["train_samples"],
                "validation": report["validation_samples"],
                "best_epoch": report["best_epoch"],
                "accuracy": round(val_metrics["accuracy"], 4),
                "balanced_accuracy": round(
                    val_metrics["balanced_accuracy"], 4
                ),
                "macro_f1": round(val_metrics["macro_f1"], 4),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
