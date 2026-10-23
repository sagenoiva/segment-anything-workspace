#!/usr/bin/env python
"""Train a plain MLP baseline on the fixed 12-class split."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from train_field2_amg_hsi_improved import class_weights, set_seed
from train_field2_mlp import (
    Field2MLP,
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


DEFAULT_ROOT = Path(r"workspace33_clean_12class")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=str(DEFAULT_ROOT / "dataset" / "multilevel_features.npz"),
    )
    parser.add_argument(
        "--split-indices",
        default=str(DEFAULT_ROOT / "model" / "split_indices.npz"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_ROOT / "mlp_baseline"),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=160)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def evaluate(model, features, labels, device, class_values):
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(features), 512):
            logits = model(
                torch.from_numpy(features[start : start + 512]).to(device)
            )
            probabilities.append(
                torch.softmax(logits, dim=1).cpu().numpy()
            )
    probabilities = np.concatenate(probabilities)
    predictions = probabilities.argmax(axis=1)
    return (
        multiclass_metrics(labels, predictions, class_values),
        predictions,
        probabilities,
    )


def save_curve(history, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history])
    axes[0].set_title("MLP training loss")
    axes[0].set_xlabel("Epoch")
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
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    data = np.load(args.data)
    split = np.load(args.split_indices)
    features = data["features"].astype(np.float32)
    category_values = data["labels"].astype(np.int64)
    soft_labels = data["soft_labels"].astype(np.float32)
    class_values = [
        int(value) for value in data["class_values"].tolist()
    ]
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in category_values],
        dtype=np.int64,
    )
    train_indices = split["train"].astype(np.int64)
    validation_indices = split["validation"].astype(np.int64)
    test_indices = split["test"].astype(np.int64)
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
    x_test = np.clip(
        standardizer.transform(features[test_indices]),
        -8.0,
        8.0,
    ).astype(np.float32)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(soft_labels[train_indices]),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    model = Field2MLP(features.shape[1], len(class_values)).to(device)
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
        labels[train_indices],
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"parameters={sum(p.numel() for p in model.parameters())} "
        f"train={len(train_indices)} validation={len(validation_indices)} "
        f"test={len(test_indices)}"
    )
    history = []
    best_state = None
    best_epoch = 0
    best_score = (-1.0, -1.0)
    best_loss = float("inf")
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
            labels[validation_indices],
            device,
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
        score = (metrics["macro_f1"], metrics["balanced_accuracy"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_loss = row["train_loss"]
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"epoch={epoch} loss={row['train_loss']:.4f} "
                f"val_acc={metrics['accuracy']:.4f} "
                f"val_bal={metrics['balanced_accuracy']:.4f} "
                f"val_f1={metrics['macro_f1']:.4f}",
                flush=True,
            )
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    results = {}
    for name, indices, split_x in (
        ("validation", validation_indices, x_validation),
        ("test", test_indices, x_test),
    ):
        metrics, predictions, probabilities = evaluate(
            model,
            split_x,
            labels[indices],
            device,
            class_values,
        )
        results[name] = metrics
        save_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]),
            class_values,
            out_dir / f"{name}_confusion_matrix.png",
        )
        with (out_dir / f"{name}_per_class.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["category", "precision", "recall", "f1", "support"]
            )
            for value in class_values:
                item = metrics["per_class"][str(value)]
                writer.writerow(
                    [
                        value,
                        item["precision"],
                        item["recall"],
                        item["f1"],
                        item["support"],
                    ]
                )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": "plain_mlp",
            "input_dim": int(features.shape[1]),
            "num_classes": len(class_values),
            "class_values": class_values,
            "standardizer_mean": standardizer.mean,
            "standardizer_scale": standardizer.scale,
            "best_epoch": best_epoch,
        },
        out_dir / "plain_mlp.pt",
    )
    save_curve(history, out_dir / "loss_accuracy.png")
    summary = {
        "architecture": "plain_mlp",
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": int(best_epoch),
        "actual_epochs": int(len(history)),
        "best_train_loss": float(best_loss),
        "metrics": results,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "actual_epochs": len(history),
                "metrics": {
                    name: {
                        "accuracy": value["accuracy"],
                        "balanced_accuracy": value[
                            "balanced_accuracy"
                        ],
                        "macro_f1": value["macro_f1"],
                    }
                    for name, value in results.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
