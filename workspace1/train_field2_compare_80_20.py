#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train comparable SAM and hyperspectral field2 models with 80/20 split."""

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
        "--mode",
        choices=["sam", "spectral", "both"],
        default="both",
    )
    parser.add_argument(
        "--split-file",
        default=r"workspace7\field2\tileclip_80_20\split_assignments.csv",
    )
    parser.add_argument(
        "--out-root",
        default=r"workspace9_多光谱mlp\train80_predict20",
    )
    parser.add_argument("--max-epochs", type=int, default=350)
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


class CompareMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        hidden1 = 256 if input_dim >= 256 else 128
        hidden2 = 128 if input_dim >= 256 else 64
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Dropout(0.40 if input_dim >= 256 else 0.45),
            nn.Linear(hidden1, hidden2),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, features):
        return self.net(features)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(mode):
    if mode == "sam":
        data = np.load(r"workspace1\field2_tileclip\mask_features.npz")
        features = np.concatenate(
            [
                data["features_mean"].astype(np.float32),
                data["features_max"].astype(np.float32),
            ],
            axis=1,
        )
        group_ids = data["group_ids"].astype(np.int64)
        categories = data["labels"].astype(np.int64)
        feature_name = "SAM mean+max"
    else:
        data = np.load(r"workspace1\field2_spectral\spectral_features.npz")
        features = np.concatenate(
            [
                data["features_mean"].astype(np.float32),
                data["features_std"].astype(np.float32),
            ],
            axis=1,
        )
        group_ids = data["group_ids"].astype(np.int64)
        categories = data["labels"].astype(np.int64)
        feature_name = "Hyperspectral mean+std"
    return features, group_ids, categories, feature_name


def evaluate(model, features, labels, device, class_values):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(features).to(device))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    predictions = probabilities.argmax(axis=1)
    return multiclass_metrics(labels, predictions, class_values), predictions


def run_mode(mode, args, split_rows):
    set_seed(args.seed)
    features, group_ids, category_values, feature_name = load_data(mode)
    class_values = sorted(np.unique(category_values).tolist())
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in category_values],
        dtype=np.int64,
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
    if np.any(train_mask & validation_mask):
        raise ValueError("train/validation group overlap")

    train_indices = np.where(train_mask)[0]
    validation_indices = np.where(validation_mask)[0]
    standardizer = Standardizer.fit(features[train_indices])
    x_train = standardizer.transform(features[train_indices])
    x_validation = standardizer.transform(features[validation_indices])
    y_train = labels[train_indices]
    y_validation = labels[validation_indices]

    out_dir = Path(args.out_root) / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    model = CompareMLP(features.shape[1], len(class_values)).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=3e-3,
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

        validation_metrics, _ = evaluate(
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
    train_metrics, train_predictions = evaluate(
        model,
        x_train,
        y_train,
        args.device,
        class_values,
    )
    validation_metrics, validation_predictions = evaluate(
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
        "feature_mode": mode,
        "feature_name": feature_name,
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "best_epoch": int(best_epoch),
    }
    model_name = (
        "mlp_sam_80_20.pt"
        if mode == "sam"
        else "mlp_hyperspectral_80_20.pt"
    )
    torch.save(checkpoint, out_dir / model_name)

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
        "mode": mode,
        "feature_name": feature_name,
        "samples": int(len(labels)),
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "train_objects": int(len(train_groups)),
        "validation_objects": int(len(validation_groups)),
        "class_values": class_values,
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
                "mode": mode,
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
    return {
        "mode": mode,
        "history": history,
        "metrics": report,
    }


def plot_comparison(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, (loss_ax, acc_ax) = plt.subplots(
        2,
        1,
        figsize=(13, 9),
        gridspec_kw={"height_ratios": [1.2, 1.0]},
    )
    colors = {"sam": "#2F80ED", "spectral": "#C0392B"}
    labels = {"sam": "SAM 80/20", "spectral": "高光谱 80/20"}
    for result in results:
        history = result["history"]
        mode = result["mode"]
        epochs = [row["epoch"] for row in history]
        loss_ax.plot(
            epochs,
            [row["train_loss"] for row in history],
            color=colors[mode],
            linewidth=2.0,
            label=labels[mode],
        )
        acc_ax.plot(
            epochs,
            [row["val_accuracy"] for row in history],
            color=colors[mode],
            linewidth=2.0,
            label=labels[mode],
        )
        best_epoch = result["metrics"]["best_epoch"]
        loss_ax.axvline(best_epoch, color=colors[mode], linestyle="--", alpha=0.35)
        acc_ax.axvline(best_epoch, color=colors[mode], linestyle="--", alpha=0.35)

    loss_ax.set_title("训练损失对比", fontsize=18, fontweight="bold")
    loss_ax.set_ylabel("Training loss")
    loss_ax.set_xlabel("Epoch")
    loss_ax.grid(True, alpha=0.25)
    loss_ax.legend()
    acc_ax.set_title("验证准确率对比", fontsize=18, fontweight="bold")
    acc_ax.set_ylabel("Validation accuracy")
    acc_ax.set_xlabel("Epoch")
    acc_ax.grid(True, alpha=0.25)
    acc_ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    split_rows = list(
        csv.DictReader(open(args.split_file, encoding="utf-8"))
    )
    modes = ["sam", "spectral"] if args.mode == "both" else [args.mode]
    results = []
    for mode in modes:
        results.append(run_mode(mode, args, split_rows))

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    plot_comparison(results, out_root / "loss_accuracy_comparison.png")
    summary = {
        result["mode"]: {
            "train_samples": result["metrics"]["train_samples"],
            "validation_samples": result["metrics"]["validation_samples"],
            "best_epoch": result["metrics"]["best_epoch"],
            "train_accuracy": result["metrics"]["train_metrics"]["accuracy"],
            "train_balanced_accuracy": result["metrics"]["train_metrics"]["balanced_accuracy"],
            "train_macro_f1": result["metrics"]["train_metrics"]["macro_f1"],
            "validation_accuracy": result["metrics"]["validation_metrics"]["accuracy"],
            "validation_balanced_accuracy": result["metrics"]["validation_metrics"]["balanced_accuracy"],
            "validation_macro_f1": result["metrics"]["validation_metrics"]["macro_f1"],
        }
        for result in results
    }
    (out_root / "comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
