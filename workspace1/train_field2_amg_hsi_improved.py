#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train a noise-robust SAM + hyperspectral MLP with grouped 80/20 split."""

import argparse
import copy
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_field2_mlp import (
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)


class CombinedMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.50),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, features):
        return self.net(features)


class WeightedCrossEntropy(nn.Module):
    def __init__(self, weights, label_smoothing):
        super().__init__()
        self.register_buffer("weights", weights)
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        return functional.cross_entropy(
            logits,
            targets,
            weight=self.weights,
            label_smoothing=self.label_smoothing,
        )


class RobustFocalDiceLoss(nn.Module):
    def __init__(
        self,
        class_weights,
        focal_alpha,
        gamma=2.0,
        label_smoothing=0.08,
        ce_weight=0.45,
        focal_weight=0.35,
        dice_weight=0.20,
    ):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.register_buffer("focal_alpha", focal_alpha)
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.ce_weight = ce_weight
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        weighted_ce = functional.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        probabilities = torch.softmax(logits, dim=1)
        pt = probabilities.gather(1, targets[:, None]).squeeze(1)
        alpha_t = self.focal_alpha[targets]
        focal = alpha_t * (1.0 - pt).pow(self.gamma) * weighted_ce

        one_hot = functional.one_hot(
            targets,
            num_classes=logits.shape[1],
        ).to(probabilities.dtype)
        intersection = (probabilities * one_hot).sum(dim=0)
        denominator = probabilities.sum(dim=0) + one_hot.sum(dim=0)
        dice = 1.0 - (
            (2.0 * intersection + 1.0) / (denominator + 1.0)
        )
        return (
            self.ce_weight * weighted_ce.mean()
            + self.focal_weight * focal.mean()
            + self.dice_weight * dice.mean()
        )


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
        default=r"workspace13_train_test\improved\model",
    )
    parser.add_argument("--max-epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def grouped_stratified_split(
    group_ids,
    category_values,
    validation_fraction,
    seed,
):
    group_to_categories = defaultdict(set)
    group_sizes = Counter(int(value) for value in group_ids)
    for group_id, category in zip(
        group_ids.tolist(),
        category_values.tolist(),
    ):
        group_to_categories[int(group_id)].add(int(category))
    inconsistent = {
        group_id: sorted(categories)
        for group_id, categories in group_to_categories.items()
        if len(categories) != 1
    }
    if inconsistent:
        raise ValueError(f"inconsistent annotation groups: {inconsistent}")

    groups_by_category = defaultdict(list)
    for group_id, categories in group_to_categories.items():
        groups_by_category[next(iter(categories))].append(group_id)

    rng = np.random.RandomState(seed)
    train_groups = set()
    validation_groups = set()
    split_rows = []
    for category in sorted(groups_by_category):
        category_groups = sorted(groups_by_category[category])
        category_samples = sum(
            group_sizes[group] for group in category_groups
        )
        if len(category_groups) <= 1:
            validation_count = 0
        else:
            validation_count = int(
                round(len(category_groups) * validation_fraction)
            )
            validation_count = max(
                1,
                min(len(category_groups) - 1, validation_count),
            )
        target_samples = int(round(category_samples * validation_fraction))
        best_groups = None
        best_error = None
        candidate = np.asarray(category_groups, dtype=np.int64)
        if validation_count:
            for _ in range(3000):
                rng.shuffle(candidate)
                selected = candidate[:validation_count]
                selected_samples = sum(
                    group_sizes[int(group)] for group in selected
                )
                error = (
                    abs(selected_samples - target_samples),
                    selected_samples,
                )
                if best_error is None or error < best_error:
                    best_error = error
                    best_groups = selected.copy()
            validation = [int(value) for value in best_groups]
        else:
            validation = []
        for group_id in validation:
            validation_groups.add(group_id)
        for group_id in category_groups:
            if group_id not in validation_groups:
                train_groups.add(group_id)
        split_rows.append(
            {
                "category": int(category),
                "groups": int(len(category_groups)),
                "train_groups": int(
                    len(category_groups) - len(validation)
                ),
                "validation_groups": int(len(validation)),
                "samples": int(category_samples),
                "validation_samples": int(
                    sum(group_sizes[group] for group in validation)
                ),
            }
        )
    if train_groups & validation_groups:
        raise ValueError("group leakage between train and validation")
    return train_groups, validation_groups, split_rows


def class_weights(labels, num_classes, power=0.70, cap=6.0):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    weights = 1.0 / np.power(np.maximum(counts, 1.0), power)
    weights /= weights.mean()
    weights = np.clip(weights, 0.5, cap)
    return torch.tensor(weights, dtype=torch.float32)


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


def train_variant(
    variant,
    x_train,
    y_train,
    x_validation,
    y_validation,
    class_values,
    args,
    seed,
):
    set_seed(seed)
    model = CombinedMLP(x_train.shape[1], len(class_values)).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=7e-4,
        weight_decay=8e-3,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.max_epochs,
        eta_min=1e-5,
    )
    if variant == "weighted_ce":
        variant_weights = class_weights(
            y_train,
            len(class_values),
            power=0.70,
            cap=6.0,
        )
        criterion = WeightedCrossEntropy(
            variant_weights,
            label_smoothing=0.05,
        ).to(args.device)
    elif variant in ("robust_focal_dice", "aggressive_focal_dice"):
        variant_weights = class_weights(
            y_train,
            len(class_values),
            power=0.70 if variant == "robust_focal_dice" else 1.00,
            cap=6.0 if variant == "robust_focal_dice" else 10.0,
        )
        focal_alpha = (
            torch.sqrt(variant_weights)
            if variant == "robust_focal_dice"
            else variant_weights
        )
        focal_alpha /= focal_alpha.mean()
        criterion = RobustFocalDiceLoss(
            class_weights=variant_weights,
            focal_alpha=focal_alpha,
        ).to(args.device)
    else:
        raise ValueError(variant)

    generator = torch.Generator()
    generator.manual_seed(seed)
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
        validation_metrics, _, _ = evaluate(
            model,
            x_validation,
            y_validation,
            args.device,
            class_values,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(sample_count, 1),
            "val_accuracy": validation_metrics["accuracy"],
            "val_balanced_accuracy": validation_metrics[
                "balanced_accuracy"
            ],
            "val_macro_f1": validation_metrics["macro_f1"],
            "learning_rate": scheduler.get_last_lr()[0],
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
                f"{variant} epoch={epoch} "
                f"loss={row['train_loss']:.4f} "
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
    return {
        "model": model,
        "criterion": criterion,
        "history": history,
        "best_epoch": best_epoch,
        "metrics": metrics,
        "predictions": predictions,
        "probabilities": probabilities,
    }


def save_history_plot(histories, out_path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, history in histories.items():
        epochs = [row["epoch"] for row in history]
        axes[0].plot(
            epochs,
            [row["train_loss"] for row in history],
            label=name,
        )
        axes[1].plot(
            epochs,
            [row["val_macro_f1"] for row in history],
            label=name,
        )
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].set_title("Validation macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.25)
    axes[1].legend()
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
    if np.intersect1d(train_indices, validation_indices).size:
        raise ValueError("sample leakage between train and validation")

    standardizer = Standardizer.fit(features[train_indices])
    x_train = standardizer.transform(features[train_indices])
    x_validation = standardizer.transform(features[validation_indices])
    x_train = np.clip(x_train, -8.0, 8.0)
    x_validation = np.clip(x_validation, -8.0, 8.0)
    y_train = labels[train_indices]
    y_validation = labels[validation_indices]
    print(
        f"train={len(train_indices)} masks/{len(train_groups)} groups, "
        f"validation={len(validation_indices)} masks/"
        f"{len(validation_groups)} groups"
    )
    results = {}
    for offset, variant in enumerate(
        [
            "weighted_ce",
            "robust_focal_dice",
            "aggressive_focal_dice",
        ]
    ):
        print(f"training variant: {variant}")
        results[variant] = train_variant(
            variant,
            x_train,
            y_train,
            x_validation,
            y_validation,
            class_values,
            args,
            args.seed + offset * 100,
        )

    selected_variant = max(
        results,
        key=lambda name: (
            results[name]["metrics"]["macro_f1"],
            results[name]["metrics"]["balanced_accuracy"],
        ),
    )
    selected = results[selected_variant]
    selected_model = selected["model"]
    checkpoint = {
        "state_dict": selected_model.state_dict(),
        "input_dim": int(features.shape[1]),
        "num_classes": len(class_values),
        "class_values": class_values,
        "feature_mode": "SAM mean+max plus hyperspectral mean+std",
        "loss_variant": selected_variant,
        "split_strategy": "annotation-group stratified, target 80/20 samples",
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "feature_clip": [-8.0, 8.0],
        "best_epoch": int(selected["best_epoch"]),
    }
    torch.save(checkpoint, out_dir / "mlp_sam_hsi_improved.pt")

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
        for index, prediction, probability in zip(
            validation_indices,
            selected["predictions"],
            selected["probabilities"],
        ):
            writer.writerow(
                [
                    int(index),
                    "validation",
                    int(group_ids[index]),
                    int(mask_ids[index]),
                    int(tile_indices[index]),
                    int(category_values[index]),
                    int(class_values[int(prediction)]),
                    float(probability[int(prediction)]),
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
            item = selected["metrics"]["per_class"][str(int(class_value))]
            writer.writerow(
                [
                    int(class_value),
                    item["precision"],
                    item["recall"],
                    item["f1"],
                    item["support"],
                ]
            )

    save_confusion_matrix(
        np.asarray(selected["metrics"]["confusion_matrix"]),
        class_values,
        out_dir / "validation_confusion_matrix.png",
    )
    for name, result in results.items():
        save_confusion_matrix(
            np.asarray(result["metrics"]["confusion_matrix"]),
            class_values,
            out_dir / f"validation_confusion_{name}.png",
        )
    plot_saved = save_history_plot(
        {
            name: result["history"]
            for name, result in results.items()
        },
        out_dir / "training_comparison.png",
    )

    metrics_report = {
        "samples": int(len(labels)),
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "train_groups": int(len(train_groups)),
        "validation_groups": int(len(validation_groups)),
        "feature_dim": int(features.shape[1]),
        "class_values": class_values,
        "selected_variant": selected_variant,
        "variants": {
            name: {
                "best_epoch": int(result["best_epoch"]),
                "actual_epochs": len(result["history"]),
                "metrics": result["metrics"],
            }
            for name, result in results.items()
        },
        "train_class_counts": {
            str(int(value)): int(
                (category_values[train_indices] == value).sum()
            )
            for value in class_values
        },
        "validation_class_counts": {
            str(int(value)): int(
                (category_values[validation_indices] == value).sum()
            )
            for value in class_values
        },
        "history_plot_saved": plot_saved,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "training_history.json").write_text(
        json.dumps(
            {
                name: result["history"]
                for name, result in results.items()
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected_variant": selected_variant,
                "train_samples": len(train_indices),
                "validation_samples": len(validation_indices),
                "validation_accuracy": selected["metrics"]["accuracy"],
                "validation_balanced_accuracy": selected["metrics"][
                    "balanced_accuracy"
                ],
                "validation_macro_f1": selected["metrics"]["macro_f1"],
                "best_epoch": selected["best_epoch"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
