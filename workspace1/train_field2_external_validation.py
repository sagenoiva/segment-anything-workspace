#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train on p4 and validate on every other annotated mask."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from train_field2_amg_hsi_improved import class_weights, set_seed
from train_field2_dual_branch import DualBranchMLP
from train_field2_mlp import Standardizer, multiclass_metrics
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-data",
        default=r"workspace16_reverse_split\train_p4\mask_features.npz",
    )
    parser.add_argument(
        "--soft-targets",
        default=r"workspace16_reverse_split\train_p4\soft_targets.npz",
    )
    parser.add_argument(
        "--validation-data",
        default=(
            r"workspace16_reverse_split"
            r"\val_other_labeled\mask_features.npz"
        ),
    )
    parser.add_argument(
        "--out-root",
        default=r"workspace16_reverse_split",
    )
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def evaluate_external(
    model,
    features,
    true_categories,
    train_class_values,
    union_class_values,
    supported_class_values,
    device,
):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(features).to(device))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    predicted_indices = probabilities.argmax(axis=1)
    predicted_categories = np.asarray(
        [
            train_class_values[int(index)]
            for index in predicted_indices
        ],
        dtype=np.int64,
    )
    union_to_index = {
        value: index for index, value in enumerate(union_class_values)
    }
    true_indices = np.asarray(
        [union_to_index[int(value)] for value in true_categories],
        dtype=np.int64,
    )
    predicted_union_indices = np.asarray(
        [union_to_index[int(value)] for value in predicted_categories],
        dtype=np.int64,
    )
    all_metrics = multiclass_metrics(
        true_indices,
        predicted_union_indices,
        union_class_values,
    )
    supported_mask = np.isin(
        true_categories,
        supported_class_values,
    )
    supported_metrics = multiclass_metrics(
        true_indices[supported_mask],
        predicted_union_indices[supported_mask],
        union_class_values,
    )
    return (
        all_metrics,
        supported_metrics,
        predicted_categories,
        probabilities,
        supported_mask,
    )


def train_variant(
    variant,
    train_features,
    train_soft,
    train_hard,
    validation_features,
    validation_categories,
    class_values,
    union_class_values,
    supported_class_values,
    args,
):
    seed = args.seed if variant == "soft" else args.seed + 100
    set_seed(seed)
    model = DualBranchMLP(len(class_values)).to(args.device)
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
        train_hard,
        len(class_values),
        power=0.70,
        cap=6.0,
    )
    focal_alpha = torch.sqrt(weights)
    focal_alpha /= focal_alpha.mean()
    criterion = SoftTargetFocalDiceLoss(
        class_weights=weights,
        focal_alpha=focal_alpha,
    ).to(args.device)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_features),
            torch.from_numpy(train_soft),
        ),
        batch_size=64,
        shuffle=True,
        generator=generator,
    )
    history = []
    best_state = None
    best_epoch = 0
    best_score = (-1.0, -1.0)
    stale = 0
    mixup_alpha = 0.2 if variant == "soft_mixup" else 0.0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(args.device)
            batch_targets = batch_targets.to(args.device)
            if mixup_alpha > 0:
                lam = float(
                    np.random.beta(mixup_alpha, mixup_alpha)
                )
                permutation = torch.randperm(
                    len(batch_features),
                    device=args.device,
                )
                batch_features = (
                    lam * batch_features
                    + (1.0 - lam) * batch_features[permutation]
                )
                batch_targets = (
                    lam * batch_targets
                    + (1.0 - lam) * batch_targets[permutation]
                )
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch_targets)
            sample_count += len(batch_targets)
        scheduler.step()
        (
            all_metrics,
            supported_metrics,
            _,
            _,
            _,
        ) = evaluate_external(
            model,
            validation_features,
            validation_categories,
            class_values,
            union_class_values,
            supported_class_values,
            args.device,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(sample_count, 1),
            "val_all_accuracy": all_metrics["accuracy"],
            "val_all_macro_f1": all_metrics["macro_f1"],
            "val_supported_accuracy": supported_metrics["accuracy"],
            "val_supported_balanced_accuracy": supported_metrics[
                "balanced_accuracy"
            ],
            "val_supported_macro_f1": supported_metrics["macro_f1"],
        }
        history.append(row)
        score = (
            supported_metrics["macro_f1"],
            supported_metrics["balanced_accuracy"],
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
                f"{variant} epoch={epoch} loss={row['train_loss']:.4f} "
                f"val_supported_f1={row['val_supported_macro_f1']:.4f} "
                f"val_all_f1={row['val_all_macro_f1']:.4f}"
            )
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    (
        all_metrics,
        supported_metrics,
        predictions,
        probabilities,
        supported_mask,
    ) = evaluate_external(
        model,
        validation_features,
        validation_categories,
        class_values,
        union_class_values,
        supported_class_values,
        args.device,
    )
    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "all_metrics": all_metrics,
        "supported_metrics": supported_metrics,
        "predictions": predictions,
        "probabilities": probabilities,
        "supported_mask": supported_mask,
        "mixup_alpha": mixup_alpha,
    }


def main():
    args = parse_args()
    train_data = np.load(args.train_data)
    validation_data = np.load(args.validation_data)
    soft_data = np.load(args.soft_targets)
    train_features = train_data["features"].astype(np.float32)
    train_categories = train_data["labels"].astype(np.int64)
    validation_features = validation_data["features"].astype(np.float32)
    validation_categories = validation_data["labels"].astype(np.int64)
    train_class_values = sorted(np.unique(train_categories).tolist())
    union_class_values = sorted(
        set(train_class_values)
        | set(np.unique(validation_categories).tolist())
    )
    supported_class_values = sorted(
        set(train_class_values)
        & set(np.unique(validation_categories).tolist())
    )
    train_to_index = {
        value: index for index, value in enumerate(train_class_values)
    }
    train_hard = np.asarray(
        [train_to_index[int(value)] for value in train_categories],
        dtype=np.int64,
    )
    source_classes = [
        int(value) for value in soft_data["class_values"].tolist()
    ]
    full_soft = soft_data["soft_labels"].astype(np.float32)
    train_soft = np.zeros(
        (len(full_soft), len(train_class_values)),
        dtype=np.float32,
    )
    for source_index, class_value in enumerate(source_classes):
        if class_value in train_to_index:
            train_soft[:, train_to_index[class_value]] += full_soft[
                :,
                source_index,
            ]
    train_soft /= np.maximum(
        train_soft.sum(axis=1, keepdims=True),
        1e-8,
    )
    standardizer = Standardizer.fit(train_features)
    train_x = np.clip(
        standardizer.transform(train_features),
        -8.0,
        8.0,
    )
    validation_x = np.clip(
        standardizer.transform(validation_features),
        -8.0,
        8.0,
    )
    print(
        f"train={len(train_x)}, validation_all={len(validation_x)}, "
        f"train_classes={train_class_values}, "
        f"validation_classes={sorted(np.unique(validation_categories).tolist())}"
    )

    results = {}
    for variant in ("soft", "soft_mixup"):
        results[variant] = train_variant(
            variant,
            train_x,
            train_soft,
            train_hard,
            validation_x,
            validation_categories,
            train_class_values,
            union_class_values,
            supported_class_values,
            args,
        )
    selected_variant = max(
        results,
        key=lambda name: (
            results[name]["supported_metrics"]["macro_f1"],
            results[name]["supported_metrics"]["balanced_accuracy"],
        ),
    )
    selected = results[selected_variant]
    out_dir = Path(args.out_root) / "selected_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": selected["model"].state_dict(),
        "architecture": "dual_branch_gated_mlp",
        "input_dim": int(train_features.shape[1]),
        "sam_dim": 512,
        "hyperspectral_dim": 144,
        "num_classes": len(train_class_values),
        "class_values": train_class_values,
        "loss_variant": f"soft_target_{selected_variant}",
        "mixup_alpha": selected["mixup_alpha"],
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "feature_clip": [-8.0, 8.0],
        "best_epoch": int(selected["best_epoch"]),
    }
    torch.save(checkpoint, out_dir / "mlp_reverse_split.pt")
    with (out_dir / "validation_predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "tile_index",
                "mask_id",
                "true_category",
                "predicted_category",
                "confidence",
            ]
        )
        for index in range(len(validation_categories)):
            writer.writerow(
                [
                    index,
                    int(validation_data["tile_indices"][index]),
                    int(validation_data["mask_ids"][index]),
                    int(validation_categories[index]),
                    int(selected["predictions"][index]),
                    float(selected["probabilities"][index].max()),
                ]
            )
    report = {
        "train_samples": int(len(train_x)),
        "validation_samples_all": int(len(validation_x)),
        "validation_samples_supported": int(
            selected["supported_mask"].sum()
        ),
        "train_class_values": train_class_values,
        "validation_class_values": sorted(
            np.unique(validation_categories).tolist()
        ),
        "supported_class_values": supported_class_values,
        "selected_variant": selected_variant,
        "variants": {
            name: {
                "best_epoch": int(result["best_epoch"]),
                "actual_epochs": len(result["history"]),
                "mixup_alpha": result["mixup_alpha"],
                "all_metrics": result["all_metrics"],
                "supported_metrics": result["supported_metrics"],
            }
            for name, result in results.items()
        },
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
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
                "train_samples": len(train_x),
                "validation_samples": len(validation_x),
                "all_accuracy": selected["all_metrics"]["accuracy"],
                "all_macro_f1": selected["all_metrics"]["macro_f1"],
                "supported_accuracy": selected["supported_metrics"][
                    "accuracy"
                ],
                "supported_macro_f1": selected["supported_metrics"][
                    "macro_f1"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
