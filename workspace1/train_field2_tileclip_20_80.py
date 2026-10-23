#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train field2 tile-clipped data with a class-balanced 20/80 split."""

import argparse
import copy
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from train_field2_mlp import (
    Field2MLP,
    Standardizer,
    class_weights,
    multiclass_metrics,
    save_confusion_matrix,
)
from train_field2_tileclip_mlp import evaluate, set_seed, write_per_class


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=r"workspace1\field2_tileclip\mask_features.npz",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace7\field2\train20_predict80",
    )
    parser.add_argument("--max-epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--balance-mode",
        choices=["sampler", "loss"],
        default="sampler",
    )
    return parser.parse_args()


def grouped_train_split(labels, groups, seed, train_ratio=0.2):
    rng = np.random.RandomState(seed)
    group_sample_counts = Counter(groups.tolist())
    group_labels = {}
    for group, label in zip(groups, labels):
        group_labels[int(group)] = int(label)

    groups_by_class = defaultdict(list)
    for group, label in group_labels.items():
        groups_by_class[label].append(group)

    train_groups = set()
    for class_label in sorted(groups_by_class):
        class_groups = groups_by_class[class_label]
        rng.shuffle(class_groups)
        class_samples = sum(group_sample_counts[group] for group in class_groups)
        target = max(1, int(round(class_samples * train_ratio)))
        selected = 0
        for group in class_groups:
            train_groups.add(group)
            selected += group_sample_counts[group]
            if selected >= target:
                break

    train_mask = np.asarray(
        [int(group) in train_groups for group in groups],
        dtype=bool,
    )
    return np.where(train_mask)[0], np.where(~train_mask)[0], train_groups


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

    train_indices, validation_indices, train_groups = grouped_train_split(
        labels,
        group_ids,
        args.seed,
        train_ratio=0.20,
    )
    validation_groups = set(group_ids.tolist()) - train_groups
    standardizer = Standardizer.fit(features[train_indices])
    x_train = standardizer.transform(features[train_indices])
    x_validation = standardizer.transform(features[validation_indices])
    y_train = labels[train_indices]
    y_validation = labels[validation_indices]

    print(
        f"train={len(train_indices)} ({len(train_groups)} objects), "
        f"validation={len(validation_indices)} ({len(validation_groups)} objects)"
    )

    class_counts = np.bincount(y_train, minlength=len(class_values))
    sample_weights = np.asarray(
        [
            1.0 / max(class_counts[int(label)], 1)
            for label in y_train
        ],
        dtype=np.float64,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    dataset = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train),
    )
    if args.balance_mode == "sampler":
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(y_train),
            replacement=True,
        )
        loader = DataLoader(
            dataset,
            batch_size=64,
            sampler=sampler,
            generator=generator,
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    else:
        loader = DataLoader(
            dataset,
            batch_size=64,
            shuffle=True,
            generator=generator,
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

    model = Field2MLP(features.shape[1], len(class_values)).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=3e-3,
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
        "feature_mode": "mean_max",
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "best_epoch": int(best_epoch),
        "split_method": (
            "20/80 grouped by annotation_id; "
            f"balance_mode={args.balance_mode}"
        ),
    }
    torch.save(checkpoint, out_dir / "mlp_field2_tileclip_20_80.pt")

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

    per_class_path = out_dir / "per_class_metrics.csv"
    write_per_class(per_class_path, "train", train_metrics, class_values)
    with per_class_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        for class_value in class_values:
            item = validation_metrics["per_class"][str(int(class_value))]
            writer.writerow(
                [
                    "validation",
                    int(class_value),
                    item["precision"],
                    item["recall"],
                    item["f1"],
                    item["support"],
                ]
            )

    report = {
        "objects": int(len(np.unique(group_ids))),
        "samples": int(len(labels)),
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "train_object_count": int(len(train_groups)),
        "validation_object_count": int(len(validation_groups)),
        "class_values": class_values,
        "best_epoch": int(best_epoch),
        "actual_epochs": len(history),
        "balance_mode": args.balance_mode,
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
                "train_objects": len(train_groups),
                "validation_objects": len(validation_groups),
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
