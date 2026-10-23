#!/usr/bin/env python
"""Train query-token SLCA on the fixed 12-class split."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader

from train_field2_amg_hsi_improved import class_weights, set_seed
from train_field2_mlp import (
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)
from train_field2_sam_querytokens import (
    LAYER_NAMES,
    QueryTokenSLCA,
    RaggedTokenDataset,
    collate_token_batch,
    evaluate,
    save_curve,
)
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


DEFAULT_ROOT = Path(r"workspace33_clean_12class")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=str(DEFAULT_ROOT / "query_features" / "query_token_features.npz"),
    )
    parser.add_argument(
        "--split-indices",
        default=str(DEFAULT_ROOT / "model" / "split_indices.npz"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_ROOT / "querytoken_model"),
    )
    parser.add_argument("--queries-per-layer", type=int, default=4)
    parser.add_argument("--global-queries", type=int, default=4)
    parser.add_argument("--token-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--diversity-weight", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def ordered_results(
    model,
    loader,
    device,
    indices,
    labels,
    class_values,
):
    predictions, probabilities, attention, sample_indices = evaluate(
        model,
        loader,
        device,
        class_values,
    )
    position_by_sample = {
        int(sample_index): position
        for position, sample_index in enumerate(indices.tolist())
    }
    ordered_predictions = np.zeros(len(indices), dtype=np.int64)
    ordered_probabilities = np.zeros(
        (len(indices), len(class_values)),
        dtype=np.float32,
    )
    ordered_attention = np.zeros(
        (len(indices), len(LAYER_NAMES)),
        dtype=np.float32,
    )
    for row_index, sample_index in enumerate(sample_indices.tolist()):
        position = position_by_sample[int(sample_index)]
        ordered_predictions[position] = predictions[row_index]
        ordered_probabilities[position] = probabilities[row_index]
        ordered_attention[position] = attention[row_index]
    metrics = multiclass_metrics(
        labels[indices],
        ordered_predictions,
        class_values,
    )
    return metrics, ordered_predictions, ordered_probabilities, ordered_attention


def save_per_class(path, metrics, class_values):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "precision", "recall", "f1", "support"])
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


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    data = np.load(args.data)
    split = np.load(args.split_indices)
    tokens = data["tokens"]
    cell_weights = data["cell_weights"]
    cell_indices = data["cell_indices"]
    offsets = data["offsets"]
    hsi_features = data["hsi_features"].astype(np.float32)
    category_values = data["labels"].astype(np.int64)
    group_ids = data["group_ids"].astype(np.int64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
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

    hsi_standardizer = Standardizer.fit(hsi_features[train_indices])
    hsi_features = np.clip(
        hsi_standardizer.transform(hsi_features),
        -8.0,
        8.0,
    ).astype(np.float32)
    train_dataset = RaggedTokenDataset(
        tokens,
        cell_weights,
        cell_indices,
        offsets,
        hsi_features,
        labels,
        soft_labels,
        train_indices,
    )
    validation_dataset = RaggedTokenDataset(
        tokens,
        cell_weights,
        cell_indices,
        offsets,
        hsi_features,
        labels,
        soft_labels,
        validation_indices,
    )
    test_dataset = RaggedTokenDataset(
        tokens,
        cell_weights,
        cell_indices,
        offsets,
        hsi_features,
        labels,
        soft_labels,
        test_indices,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_token_batch,
        generator=torch.Generator().manual_seed(args.seed),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_token_batch,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_token_batch,
    )
    model = QueryTokenSLCA(
        layer_count=tokens.shape[1],
        token_dim=args.token_dim,
        queries_per_layer=args.queries_per_layer,
        global_queries=args.global_queries,
        num_classes=len(class_values),
        hsi_mode="separate",
    ).to(device)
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
        json.dumps(
            {
                "parameters": int(
                    sum(p.numel() for p in model.parameters())
                ),
                "train": len(train_indices),
                "validation": len(validation_indices),
                "test": len(test_indices),
                "tokens": int(len(tokens)),
                "layers": int(tokens.shape[1]),
                "token_dim": int(tokens.shape[2]),
            },
            ensure_ascii=False,
            indent=2,
        )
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
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                batch["tokens"].to(device),
                batch["mask"].to(device),
                batch["weights"].to(device),
                batch["hsi"].to(device),
            )
            loss = criterion(
                outputs["logits"],
                batch["soft_label"].to(device),
            )
            loss = (
                loss
                + args.diversity_weight
                * model.query_diversity_loss()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch["label"])
            sample_count += len(batch["label"])
        scheduler.step()
        metrics, _, _, _ = ordered_results(
            model,
            validation_loader,
            device,
            validation_indices,
            labels,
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
    for name, loader, indices in (
        ("validation", validation_loader, validation_indices),
        ("test", test_loader, test_indices),
    ):
        metrics, predictions, probabilities, attention = ordered_results(
            model,
            loader,
            device,
            indices,
            labels,
            class_values,
        )
        results[name] = metrics
        save_per_class(
            out_dir / f"{name}_per_class.csv",
            metrics,
            class_values,
        )
        save_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]),
            class_values,
            out_dir / f"{name}_confusion_matrix.png",
        )
        confidence = probabilities[
            np.arange(len(predictions)),
            predictions,
        ]
        with (out_dir / f"{name}_predictions.csv").open(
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
                    "group_id",
                    "true_category",
                    "predicted_category",
                    "confidence",
                    *[f"attention_{layer}" for layer in LAYER_NAMES],
                ]
            )
            for position, sample_index in enumerate(indices):
                writer.writerow(
                    [
                        int(sample_index),
                        int(tile_indices[sample_index]),
                        int(mask_ids[sample_index]),
                        int(group_ids[sample_index]),
                        int(category_values[sample_index]),
                        int(class_values[int(predictions[position])]),
                        float(confidence[position]),
                        *[
                            float(value)
                            for value in attention[position]
                        ],
                    ]
                )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": "sam_query_tokens_slca",
            "layer_names": list(LAYER_NAMES),
            "layer_count": int(tokens.shape[1]),
            "token_dim": args.token_dim,
            "queries_per_layer": args.queries_per_layer,
            "global_queries": args.global_queries,
            "hsi_mode": "separate",
            "num_classes": len(class_values),
            "class_values": class_values,
            "hsi_standardizer_mean": hsi_standardizer.mean,
            "hsi_standardizer_scale": hsi_standardizer.scale,
            "best_epoch": best_epoch,
        },
        out_dir / "query_token_slca.pt",
    )
    save_curve(history, out_dir / "loss_accuracy.png")
    (out_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "architecture": "sam_query_tokens_slca",
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": int(best_epoch),
        "actual_epochs": int(len(history)),
        "best_train_loss": float(best_loss),
        "class_values": class_values,
        "metrics": results,
        "training_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "test_samples": int(len(test_indices)),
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
