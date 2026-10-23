#!/usr/bin/env python
"""Train sparse GAT on the fixed 12-class feature split."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch

from train_field2_amg_hsi_improved import class_weights, set_seed
from train_field2_mlp import (
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)
from train_field2_sam_gat import (
    SparseGATClassifier,
    save_curve,
    subgraph,
)
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


DEFAULT_ROOT = Path(r"workspace33_clean_12class")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--graph",
        default=str(
            DEFAULT_ROOT / "graph" / "sam_instance_graph.npz"
        ),
    )
    parser.add_argument(
        "--split-indices",
        default=str(DEFAULT_ROOT / "model" / "split_indices.npz"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_ROOT / "gat_model"),
    )
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def evaluate(model, features, labels, edges, weights, device, values):
    model.eval()
    with torch.no_grad():
        logits = model(features, edges, weights)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    predictions = probabilities.argmax(axis=1)
    metrics = multiclass_metrics(
        labels.detach().cpu().numpy(),
        predictions,
        values,
    )
    return metrics, predictions, probabilities


def save_per_class(path, metrics, class_values):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "precision", "recall", "f1", "support"])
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


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    graph = np.load(args.graph)
    split = np.load(args.split_indices)
    embeddings = graph["embeddings"].astype(np.float32)
    category_values = graph["labels"].astype(np.int64)
    soft_labels = graph["soft_labels"].astype(np.float32)
    class_values = [
        int(value) for value in graph["class_values"].tolist()
    ]
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in category_values],
        dtype=np.int64,
    )
    edge_index = graph["edge_index"].astype(np.int64)
    edge_weight = graph["edge_weight"].astype(np.float32)
    train_indices = split["train"].astype(np.int64)
    validation_indices = split["validation"].astype(np.int64)
    test_indices = split["test"].astype(np.int64)
    splits = {
        "training": train_indices,
        "validation": validation_indices,
        "test": test_indices,
    }
    subgraphs = {}
    for name, indices in splits.items():
        edges, weights = subgraph(
            edge_index,
            edge_weight,
            indices,
            len(labels),
        )
        subgraphs[name] = (
            torch.from_numpy(edges).to(device),
            torch.from_numpy(weights).to(device),
        )
    standardizer = Standardizer.fit(embeddings[train_indices])
    features = np.clip(
        standardizer.transform(embeddings),
        -8.0,
        8.0,
    ).astype(np.float32)
    feature_tensors = {
        name: torch.from_numpy(features[indices]).to(device)
        for name, indices in splits.items()
    }
    label_tensors = {
        name: torch.from_numpy(labels[indices]).to(device)
        for name, indices in splits.items()
    }
    soft_train = torch.from_numpy(
        soft_labels[train_indices]
    ).to(device)

    model = SparseGATClassifier(
        input_dim=embeddings.shape[1],
        num_classes=len(class_values),
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        dropout=args.dropout,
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
                "edges": {
                    name: int(items[0].shape[1])
                    for name, items in subgraphs.items()
                },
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
        optimizer.zero_grad(set_to_none=True)
        edges, edge_w = subgraphs["training"]
        logits = model(feature_tensors["training"], edges, edge_w)
        loss = criterion(logits, soft_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        edges, edge_w = subgraphs["validation"]
        metrics, _, _ = evaluate(
            model,
            feature_tensors["validation"],
            label_tensors["validation"],
            edges,
            edge_w,
            device,
            class_values,
        )
        row = {
            "epoch": epoch,
            "train_loss": float(loss.item()),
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
    for name in ("validation", "test"):
        edges, edge_w = subgraphs[name]
        category_labels = category_values[splits[name]]
        metrics, predictions, probabilities = evaluate(
            model,
            feature_tensors[name],
            label_tensors[name],
            edges,
            edge_w,
            device,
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
                    "true_category",
                    "predicted_category",
                    "confidence",
                ]
            )
            for position, sample_index in enumerate(splits[name]):
                writer.writerow(
                    [
                        int(sample_index),
                        int(category_labels[position]),
                        int(class_values[int(predictions[position])]),
                        float(confidence[position]),
                    ]
                )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": "sparse_gat_slca",
            "input_dim": int(embeddings.shape[1]),
            "num_classes": len(class_values),
            "class_values": class_values,
            "hidden_dim": args.hidden_dim,
            "heads": args.heads,
            "dropout": args.dropout,
            "standardizer_mean": standardizer.mean,
            "standardizer_scale": standardizer.scale,
            "best_epoch": best_epoch,
            "adjacency_radius": 2,
            "knn": 4,
        },
        out_dir / "sparse_gat.pt",
    )
    save_curve(history, out_dir / "loss_accuracy.png")
    (out_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "architecture": "sparse_gat_slca",
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": int(best_epoch),
        "actual_epochs": int(len(history)),
        "best_train_loss": float(best_loss),
        "class_values": class_values,
        "training_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "test_samples": int(len(test_indices)),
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
