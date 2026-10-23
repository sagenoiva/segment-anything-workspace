#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train the total-annotation SAM+HSI SLCA model with a 9/1/1 split."""

import argparse
import copy
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from train_field2_amg_hsi_improved import class_weights, set_seed
from train_field2_mlp import (
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)
from train_field2_sam_multilevel_slca import (
    SAM_SOURCE_NAMES,
    SOURCE_NAMES,
    SLCAMultiLevelFusion,
    evaluate,
    source_dims_from_summary,
)
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


DEFAULT_ROOT = Path(r"workspace30_total_slca_hsi_911")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=str(DEFAULT_ROOT / "dataset" / "multilevel_features.npz"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_ROOT / "model"),
    )
    parser.add_argument(
        "--split-indices",
        default="",
        help="Optional fixed split NPZ with train/validation/test arrays.",
    )
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-trials", type=int, default=4000)
    parser.add_argument("--max-epochs", type=int, default=160)
    parser.add_argument("--patience", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--token-dim", type=int, default=128)
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def grouped_stratified_three_way_split(
    group_ids,
    categories,
    validation_fraction,
    test_fraction,
    seed,
    trials,
):
    group_sizes = Counter(int(value) for value in group_ids)
    group_to_category = {}
    for group_id, category in zip(
        group_ids.tolist(),
        categories.tolist(),
    ):
        group_id = int(group_id)
        category = int(category)
        previous = group_to_category.setdefault(group_id, category)
        if previous != category:
            raise ValueError(
                f"group {group_id} has categories {previous} and {category}"
            )

    groups_by_category = defaultdict(list)
    for group_id, category in group_to_category.items():
        groups_by_category[category].append(group_id)
    rng = np.random.RandomState(seed)
    train_groups = set()
    validation_groups = set()
    test_groups = set()
    split_rows = []
    for category in sorted(groups_by_category):
        category_groups = np.asarray(
            sorted(groups_by_category[category]),
            dtype=np.int64,
        )
        group_count = len(category_groups)
        total_samples = sum(
            group_sizes[int(group)] for group in category_groups
        )
        if group_count >= 3:
            validation_group_count = max(
                1,
                int(round(group_count * validation_fraction)),
            )
            test_group_count = max(
                1,
                int(round(group_count * test_fraction)),
            )
            if validation_group_count + test_group_count >= group_count:
                validation_group_count = 1
                test_group_count = 1
        elif group_count == 2:
            validation_group_count = 1
            test_group_count = 0
        else:
            validation_group_count = 0
            test_group_count = 0

        target_validation = total_samples * validation_fraction
        target_test = total_samples * test_fraction
        best = None
        if validation_group_count or test_group_count:
            trial_count = max(100, int(trials))
            for _ in range(trial_count):
                candidate = rng.permutation(category_groups)
                validation = candidate[:validation_group_count]
                test = candidate[
                    validation_group_count:
                    validation_group_count + test_group_count
                ]
                validation_samples = sum(
                    group_sizes[int(group)] for group in validation
                )
                test_samples = sum(
                    group_sizes[int(group)] for group in test
                )
                train_samples = (
                    total_samples - validation_samples - test_samples
                )
                target_train = total_samples * (
                    1.0
                    - validation_fraction
                    - test_fraction
                )
                error = (
                    abs(validation_samples - target_validation)
                    + abs(test_samples - target_test)
                    + 0.25 * abs(train_samples - target_train)
                )
                if best is None or error < best[0]:
                    best = (
                        error,
                        validation.copy(),
                        test.copy(),
                        validation_samples,
                        test_samples,
                        train_samples,
                    )
        else:
            validation = np.asarray([], dtype=np.int64)
            test = np.asarray([], dtype=np.int64)
            validation_samples = 0
            test_samples = 0
            best = (
                0.0,
                validation,
                test,
                validation_samples,
                test_samples,
                total_samples,
            )

        (
            _,
            validation,
            test,
            validation_samples,
            test_samples,
            train_samples,
        ) = best
        train_category_groups = [
            int(group)
            for group in category_groups
            if int(group) not in set(validation.tolist())
            and int(group) not in set(test.tolist())
        ]
        train_groups.update(train_category_groups)
        validation_groups.update(int(group) for group in validation)
        test_groups.update(int(group) for group in test)
        split_rows.append(
            {
                "category": category,
                "groups": group_count,
                "train_groups": len(train_category_groups),
                "validation_groups": int(len(validation)),
                "test_groups": int(len(test)),
                "samples": total_samples,
                "train_samples": int(train_samples),
                "validation_samples": int(validation_samples),
                "test_samples": int(test_samples),
            }
        )

    if train_groups & validation_groups:
        raise ValueError("train/validation group overlap")
    if train_groups & test_groups:
        raise ValueError("train/test group overlap")
    if validation_groups & test_groups:
        raise ValueError("validation/test group overlap")
    return train_groups, validation_groups, test_groups, split_rows


def save_training_curves(history, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history])
    axes[0].set_title("Training loss")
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


def save_per_class(path, metrics, class_values):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["category", "precision", "recall", "f1", "support"]
        )
        for class_value in class_values:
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


def save_predictions(
    path,
    split_name,
    indices,
    labels,
    categories,
    predictions,
    predicted_categories,
    probabilities,
    group_ids,
    mask_ids,
    tile_indices,
    tile_name_lookup,
):
    confidence = probabilities[
        np.arange(len(predictions)),
        predictions,
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "split",
                "tile",
                "mask_id",
                "group_id",
                "true_index",
                "true_category",
                "predicted_index",
                "predicted_category",
                "confidence",
            ]
        )
        for position, sample_index in enumerate(indices):
            writer.writerow(
                [
                    int(sample_index),
                    split_name,
                    tile_name_lookup[int(tile_indices[sample_index])],
                    int(mask_ids[sample_index]),
                    int(group_ids[sample_index]),
                    int(labels[position]),
                    int(categories[position]),
                    int(predictions[position]),
                    int(predicted_categories[position]),
                    float(confidence[position]),
                ]
            )


def main():
    args = parse_args()
    if not np.isclose(
        args.train_fraction
        + args.validation_fraction
        + args.test_fraction,
        1.0,
    ):
        raise ValueError("split fractions must sum to 1")
    set_seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    data_path = Path(args.data)
    data = np.load(data_path)
    features = data["features"].astype(np.float32)
    categories = data["labels"].astype(np.int64)
    group_ids = data["group_ids"].astype(np.int64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    tile_names = data["tile_names"].astype(str)
    soft_labels = data["soft_labels"].astype(np.float32)
    class_values = [
        int(value) for value in data["class_values"].tolist()
    ]
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in categories],
        dtype=np.int64,
    )
    if soft_labels.shape != (len(labels), len(class_values)):
        raise ValueError("soft label shape does not match class count")
    source_dims = source_dims_from_summary(data_path)
    if sum(source_dims) != features.shape[1]:
        raise ValueError("source dimensions do not match feature width")
    tile_name_lookup = {
        index: str(name) for index, name in enumerate(tile_names)
    }
    if len(tile_indices) and tile_indices.max() >= len(tile_names):
        summary_path = data_path.with_suffix(".json")
        summary = json.loads(
            summary_path.read_text(encoding="utf-8")
        )
        processed_names = set(summary["tile_summaries"])
        all_tile_names = [
            path.name[: -len("_segmentation.tif")]
            for path in sorted(
                Path(r"output_mask\band4_10m").glob(
                    "*_segmentation.tif"
                )
            )
        ]
        tile_name_lookup = {
            index: name
            for index, name in enumerate(all_tile_names)
            if name in processed_names
        }

    if args.split_indices:
        fixed_split = np.load(args.split_indices)
        train_indices = fixed_split["train"].astype(np.int64)
        validation_indices = fixed_split["validation"].astype(np.int64)
        test_indices = fixed_split["test"].astype(np.int64)
        train_groups = set(group_ids[train_indices].astype(int).tolist())
        validation_groups = set(
            group_ids[validation_indices].astype(int).tolist()
        )
        test_groups = set(group_ids[test_indices].astype(int).tolist())
        split_rows = []
        for category in sorted(set(categories.tolist())):
            category_mask = categories == category
            split_rows.append(
                {
                    "category": int(category),
                    "groups": int(
                        len(
                            set(
                                group_ids[category_mask]
                                .astype(int)
                                .tolist()
                            )
                        )
                    ),
                    "train_groups": int(
                        len(
                            set(
                                group_ids[
                                    category_mask
                                    & np.isin(
                                        group_ids,
                                        list(train_groups),
                                    )
                                ]
                                .astype(int)
                                .tolist()
                            )
                        )
                    ),
                    "validation_groups": int(
                        len(
                            set(
                                group_ids[
                                    category_mask
                                    & np.isin(
                                        group_ids,
                                        list(validation_groups),
                                    )
                                ]
                                .astype(int)
                                .tolist()
                            )
                        )
                    ),
                    "test_groups": int(
                        len(
                            set(
                                group_ids[
                                    category_mask
                                    & np.isin(
                                        group_ids,
                                        list(test_groups),
                                    )
                                ]
                                .astype(int)
                                .tolist()
                            )
                        )
                    ),
                    "samples": int(category_mask.sum()),
                    "train_samples": int(
                        np.sum(categories[train_indices] == category)
                    ),
                    "validation_samples": int(
                        np.sum(
                            categories[validation_indices] == category
                        )
                    ),
                    "test_samples": int(
                        np.sum(categories[test_indices] == category)
                    ),
                }
            )
    else:
        (
            train_groups,
            validation_groups,
            test_groups,
            split_rows,
        ) = grouped_stratified_three_way_split(
            group_ids,
            categories,
            args.validation_fraction,
            args.test_fraction,
            args.seed,
            args.split_trials,
        )
        train_indices = np.where(
            np.isin(group_ids, list(train_groups))
        )[0]
        validation_indices = np.where(
            np.isin(group_ids, list(validation_groups))
        )[0]
        test_indices = np.where(
            np.isin(group_ids, list(test_groups))
        )[0]
    split_sets = [
        set(train_indices.tolist()),
        set(validation_indices.tolist()),
        set(test_indices.tolist()),
    ]
    if any(
        split_sets[first] & split_sets[second]
        for first in range(3)
        for second in range(first + 1, 3)
    ):
        raise ValueError("sample overlap between dataset splits")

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
    y_train = labels[train_indices]
    y_validation = labels[validation_indices]
    y_test = labels[test_indices]
    y_train_soft = soft_labels[train_indices]

    model = SLCAMultiLevelFusion(
        source_dims=source_dims,
        num_classes=len(class_values),
        token_dim=args.token_dim,
        hsi_mode="separate",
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
        y_train,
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
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(y_train_soft),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {
                "parameters": parameter_count,
                "samples": len(features),
                "groups": int(np.unique(group_ids).size),
                "train_samples": len(train_indices),
                "validation_samples": len(validation_indices),
                "test_samples": len(test_indices),
                "train_groups": len(train_groups),
                "validation_groups": len(validation_groups),
                "test_groups": len(test_groups),
                "feature_dim": int(features.shape[1]),
                "class_values": class_values,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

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
        for batch_x, batch_soft in loader:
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
                    lam * batch_x
                    + (1.0 - lam) * batch_x[permutation]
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
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"epoch={epoch} loss={row['train_loss']:.4f} "
                f"val_acc={metrics['accuracy']:.4f} "
                f"val_bal={metrics['balanced_accuracy']:.4f} "
                f"val_f1={metrics['macro_f1']:.4f}",
                flush=True,
            )
        if stale >= args.patience:
            print(f"early_stop_epoch={epoch}", flush=True)
            break

    model.load_state_dict(best_state)
    split_payloads = {
        "training": (
            train_indices,
            x_train,
            y_train,
            categories[train_indices],
        ),
        "validation": (
            validation_indices,
            x_validation,
            y_validation,
            categories[validation_indices],
        ),
        "test": (
            test_indices,
            x_test,
            y_test,
            categories[test_indices],
        ),
    }
    split_metrics = {}
    attention_mean = None
    for split_name, (
        indices,
        split_x,
        split_y,
        split_categories,
    ) in split_payloads.items():
        metrics, predictions, probabilities, attention = evaluate(
            model,
            split_x,
            split_y,
            device,
            class_values,
        )
        split_metrics[split_name] = metrics
        if split_name == "validation":
            attention_mean = {
                name: float(value)
                for name, value in zip(
                    SAM_SOURCE_NAMES,
                    attention.mean(axis=0),
                )
            }
        save_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]),
            class_values,
            out_dir / f"{split_name}_confusion_matrix.png",
        )
        save_per_class(
            out_dir / f"{split_name}_per_class.csv",
            metrics,
            class_values,
        )
        save_predictions(
            out_dir / f"{split_name}_predictions.csv",
            split_name,
            indices,
            split_y,
            split_categories,
            predictions,
            np.asarray(
                [
                    class_values[int(prediction)]
                    for prediction in predictions
                ],
                dtype=np.int64,
            ),
            probabilities,
            group_ids,
            mask_ids,
            tile_indices,
            tile_name_lookup,
        )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": "slca_multilevel_sam_hsi",
            "source_names": list(SOURCE_NAMES),
            "source_dims": source_dims,
            "num_classes": len(class_values),
            "class_values": class_values,
            "parameter_count": parameter_count,
            "token_dim": args.token_dim,
            "hsi_mode": "separate",
            "mixup_alpha": args.mixup_alpha,
            "standardizer_mean": standardizer.mean,
            "standardizer_scale": standardizer.scale,
            "feature_clip": [-8.0, 8.0],
            "best_epoch": best_epoch,
            "split_fractions": {
                "training": args.train_fraction,
                "validation": args.validation_fraction,
                "test": args.test_fraction,
            },
        },
        out_dir / "slca_multilevel_911.pt",
    )
    np.savez_compressed(
        out_dir / "split_indices.npz",
        train=train_indices,
        validation=validation_indices,
        test=test_indices,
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
                "split",
                "tile",
                "mask_id",
                "group_id",
                "category",
            ]
        )
        split_by_index = {}
        for split_name, indices in (
            ("training", train_indices),
            ("validation", validation_indices),
            ("test", test_indices),
        ):
            for index in indices:
                split_by_index[int(index)] = split_name
        for index in range(len(labels)):
            writer.writerow(
                [
                    index,
                    split_by_index[int(index)],
                    tile_name_lookup[int(tile_indices[index])],
                    int(mask_ids[index]),
                    int(group_ids[index]),
                    int(categories[index]),
                ]
            )
    with (out_dir / "group_split.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(split_rows[0]),
        )
        writer.writeheader()
        writer.writerows(split_rows)
    with (out_dir / "split_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "split",
                "samples",
                "sample_fraction",
                "groups",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
            ]
        )
        for split_name, indices in (
            ("training", train_indices),
            ("validation", validation_indices),
            ("test", test_indices),
        ):
            metrics = split_metrics[split_name]
            writer.writerow(
                [
                    split_name,
                    len(indices),
                    len(indices) / len(features),
                    len(
                        set(group_ids[indices].astype(int).tolist())
                    ),
                    metrics["accuracy"],
                    metrics["balanced_accuracy"],
                    metrics["macro_f1"],
                ]
            )

    save_training_curves(history, out_dir / "loss_accuracy.png")
    (out_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    result = {
        "experiment": "total_gt_sam_hsi_slca_911",
        "annotation_source": (
            r"F:\桌面\数据\总\GT.shp"
        ),
        "dataset": {
            "samples": int(len(features)),
            "groups": int(np.unique(group_ids).size),
            "feature_dim": int(features.shape[1]),
            "class_values": class_values,
            "class_counts": {
                str(class_value): int(
                    (categories == class_value).sum()
                )
                for class_value in class_values
            },
        },
        "model": {
            "architecture": "slca_multilevel_sam_hsi",
            "uses_raw_image_branch": False,
            "uses_gat": False,
            "hsi_mode": "separate",
            "mixup_alpha": args.mixup_alpha,
            "parameters": parameter_count,
            "best_epoch": best_epoch,
            "actual_epochs": len(history),
            "best_train_loss": best_train_loss,
        },
        "split": {
            "strategy": "annotation-group-isolated stratified 9/1/1",
            "target_fractions": {
                "training": args.train_fraction,
                "validation": args.validation_fraction,
                "test": args.test_fraction,
            },
            "actual": {
                split_name: {
                    "samples": int(len(indices)),
                    "sample_fraction": float(len(indices) / len(features)),
                    "groups": int(
                        len(set(group_ids[indices].astype(int).tolist()))
                    ),
                }
                for split_name, indices in (
                    ("training", train_indices),
                    ("validation", validation_indices),
                    ("test", test_indices),
                )
            },
            "rows": split_rows,
        },
        "metrics": split_metrics,
        "mean_validation_source_attention": attention_mean,
        "outputs": {
            "model": str(
                (out_dir / "slca_multilevel_911.pt").resolve()
            ),
            "split_indices": str(
                (out_dir / "split_indices.npz").resolve()
            ),
            "loss_curve": str(
                (out_dir / "loss_accuracy.png").resolve()
            ),
            "split_summary": str(
                (out_dir / "split_summary.csv").resolve()
            ),
        },
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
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
                    for name, value in split_metrics.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
