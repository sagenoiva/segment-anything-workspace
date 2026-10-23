#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train a sparse multi-head GAT on frozen SLCA mask embeddings."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from torch import nn

from train_field2_amg_hsi_improved import (
    class_weights,
    set_seed,
)
from train_field2_mlp import (
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--graph",
        default=r"workspace27_sam_gat\graphs\train_graph.npz",
    )
    parser.add_argument(
        "--split",
        default=(
            r"workspace21_sam_multilevel"
            r"\model_no_mixup\split_assignments.csv"
        ),
    )
    parser.add_argument(
        "--base-predictions",
        default=(
            r"workspace21_sam_multilevel"
            r"\model_no_mixup\predictions.csv"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace27_sam_gat\model",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--max-epochs", type=int, default=220)
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


class SparseGATLayer(nn.Module):
    def __init__(self, input_dim, output_dim, heads, dropout):
        super().__init__()
        self.output_dim = output_dim
        self.heads = heads
        total_dim = output_dim * heads
        self.source_projection = nn.Linear(
            input_dim,
            total_dim,
            bias=False,
        )
        self.source_attention = nn.Parameter(
            torch.empty(1, heads, 1, output_dim)
        )
        self.destination_attention = nn.Parameter(
            torch.empty(1, heads, 1, output_dim)
        )
        nn.init.xavier_uniform_(self.source_attention)
        nn.init.xavier_uniform_(self.destination_attention)
        self.edge_projection = nn.Linear(1, heads)
        self.residual = (
            nn.Identity()
            if input_dim == total_dim
            else nn.Linear(input_dim, total_dim, bias=False)
        )
        self.norm = nn.LayerNorm(total_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, features, edge_index, edge_weight, node_count):
        source, destination = edge_index
        projected = self.source_projection(features).view(
            node_count,
            self.heads,
            self.output_dim,
        )
        source_values = projected[source]
        destination_values = projected[destination]
        source_score = (
            source_values * self.source_attention.squeeze(2)
        ).sum(dim=-1)
        destination_score = (
            destination_values
            * self.destination_attention.squeeze(2)
        ).sum(dim=-1)
        edge_bias = self.edge_projection(
            edge_weight.unsqueeze(-1)
        )
        scores = functional.leaky_relu(
            source_score + destination_score + edge_bias,
            negative_slope=0.2,
        )
        maximum = torch.full(
            (node_count, self.heads),
            -torch.inf,
            device=features.device,
            dtype=features.dtype,
        )
        maximum.scatter_reduce_(
            0,
            destination.unsqueeze(1).expand(-1, self.heads),
            scores,
            reduce="amax",
            include_self=True,
        )
        weights = torch.exp(scores - maximum[destination])
        denominator = torch.zeros_like(maximum)
        denominator.index_add_(
            0,
            destination,
            weights,
        )
        weights = weights / denominator[destination].clamp_min(1e-12)
        messages = (
            weights.unsqueeze(-1)
            * source_values
        )
        output = torch.zeros(
            (node_count, self.heads, self.output_dim),
            device=features.device,
            dtype=features.dtype,
        )
        output.index_add_(0, destination, messages)
        output = output.reshape(
            node_count,
            self.heads * self.output_dim,
        )
        output = output + self.residual(features)
        output = self.norm(output)
        output = self.activation(output)
        return self.dropout(output)


class SparseGATClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes,
        hidden_dim=128,
        heads=4,
        dropout=0.30,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.layer1 = SparseGATLayer(
            input_dim,
            hidden_dim,
            heads,
            dropout,
        )
        self.layer2 = SparseGATLayer(
            hidden_dim * heads,
            hidden_dim,
            heads,
            dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * heads, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, features, edge_index, edge_weight):
        node_count = len(features)
        loop = torch.arange(
            node_count,
            device=features.device,
        )
        all_edges = torch.cat(
            [
                edge_index,
                torch.stack([loop, loop], dim=0),
            ],
            dim=1,
        )
        all_weights = torch.cat(
            [
                edge_weight,
                torch.ones(
                    node_count,
                    device=features.device,
                    dtype=edge_weight.dtype,
                ),
            ]
        )
        features = self.input_norm(features)
        features = self.layer1(
            features,
            all_edges,
            all_weights,
            node_count,
        )
        features = self.layer2(
            features,
            all_edges,
            all_weights,
            node_count,
        )
        return self.classifier(features)


def subgraph(edge_index, edge_weight, node_indices, total_nodes):
    node_mask = np.zeros(total_nodes, dtype=bool)
    node_mask[node_indices] = True
    keep = node_mask[edge_index[0]] & node_mask[edge_index[1]]
    edges = edge_index[:, keep]
    weights = edge_weight[keep]
    remap = np.full(total_nodes, -1, dtype=np.int64)
    remap[node_indices] = np.arange(len(node_indices))
    return remap[edges], weights


def evaluate(model, features, labels, edge_index, edge_weight, device):
    model.eval()
    with torch.no_grad():
        logits = model(features, edge_index, edge_weight)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    predictions = probabilities.argmax(axis=1)
    return (
        predictions,
        probabilities,
        multiclass_metrics(labels, predictions, list(range(12))),
    )


def save_curve(history, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history])
    axes[0].set_title("GAT training loss")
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
    graph = np.load(args.graph)
    embeddings = graph["embeddings"].astype(np.float32)
    labels_raw = graph["labels"].astype(np.int64)
    soft_labels = graph["soft_labels"].astype(np.float32)
    mask_ids = graph["mask_ids"].astype(np.int64)
    group_ids = graph["group_ids"].astype(np.int64)
    tile_indices = graph["tile_indices"].astype(np.int64)
    class_values = [
        int(value) for value in graph["class_values"].tolist()
    ]
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in labels_raw],
        dtype=np.int64,
    )
    split_frame = pd.read_csv(args.split)
    split_values = split_frame["split"].to_numpy()
    train_indices = np.where(split_values == "training")[0]
    validation_indices = np.where(split_values == "validation")[0]
    edge_index = graph["edge_index"].astype(np.int64)
    edge_weight = graph["edge_weight"].astype(np.float32)
    train_edges, train_weights = subgraph(
        edge_index,
        edge_weight,
        train_indices,
        len(labels),
    )
    validation_edges, validation_weights = subgraph(
        edge_index,
        edge_weight,
        validation_indices,
        len(labels),
    )

    standardizer = Standardizer.fit(embeddings[train_indices])
    train_features = np.clip(
        standardizer.transform(embeddings[train_indices]),
        -8.0,
        8.0,
    ).astype(np.float32)
    validation_features = np.clip(
        standardizer.transform(embeddings[validation_indices]),
        -8.0,
        8.0,
    ).astype(np.float32)
    x_train = torch.from_numpy(train_features).to(device)
    x_validation = torch.from_numpy(validation_features).to(device)
    train_edge_index = torch.from_numpy(train_edges).to(device)
    train_edge_weight = torch.from_numpy(train_weights).to(device)
    validation_edge_index = torch.from_numpy(
        validation_edges
    ).to(device)
    validation_edge_weight = torch.from_numpy(
        validation_weights
    ).to(device)
    y_train = torch.from_numpy(labels[train_indices]).to(device)
    y_validation = labels[validation_indices]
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
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-4,
        weight_decay=1e-2,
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
    best_state = None
    best_score = (-1.0, -1.0)
    best_epoch = 0
    best_loss = float("inf")
    stale = 0
    history = []
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"parameters={parameter_count}, train_nodes={len(train_indices)}, "
        f"train_edges={train_edges.shape[1]}, "
        f"validation_nodes={len(validation_indices)}, "
        f"validation_edges={validation_edges.shape[1]}"
    )
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(
            x_train,
            train_edge_index,
            train_edge_weight,
        )
        loss = criterion(logits, soft_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        predictions, _, metrics = evaluate(
            model,
            x_validation,
            y_validation,
            validation_edge_index,
            validation_edge_weight,
            device,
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
        if epoch == 1 or epoch % 20 == 0:
            print(
                f"epoch={epoch} loss={row['train_loss']:.4f} "
                f"val_acc={metrics['accuracy']:.4f} "
                f"val_bal={metrics['balanced_accuracy']:.4f} "
                f"val_f1={metrics['macro_f1']:.4f}"
            )
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    predictions, probabilities, metrics = evaluate(
        model,
        x_validation,
        y_validation,
        validation_edge_index,
        validation_edge_weight,
        device,
    )
    predicted_categories = np.asarray(
        [class_values[int(index)] for index in predictions],
        dtype=np.int64,
    )
    base_by_sample = {}
    with Path(args.base_predictions).open(
        encoding="utf-8",
        newline="",
    ) as handle:
        for row in csv.DictReader(handle):
            base_by_sample[int(row["sample_index"])] = int(
                row["predicted_category"]
            )
    with (out_dir / "predictions.csv").open(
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
                "base_category",
                "graph_category",
                "confidence",
            ]
        )
        for position, index in enumerate(validation_indices):
            writer.writerow(
                [
                    int(index),
                    int(tile_indices[index]),
                    int(mask_ids[index]),
                    int(labels_raw[index]),
                    int(base_by_sample.get(int(index), -1)),
                    int(predicted_categories[position]),
                    float(probabilities[position].max()),
                ]
            )
    checkpoint = {
        "state_dict": model.state_dict(),
        "architecture": "sparse_gat_slca_embeddings",
        "input_dim": int(embeddings.shape[1]),
        "hidden_dim": args.hidden_dim,
        "heads": args.heads,
        "num_classes": len(class_values),
        "class_values": class_values,
        "parameter_count": int(parameter_count),
        "standardizer_mean": standardizer.mean,
        "standardizer_scale": standardizer.scale,
        "feature_clip": [-8.0, 8.0],
        "best_epoch": int(best_epoch),
        "adjacency_radius_pixels": 2,
        "knn": 4,
    }
    torch.save(checkpoint, out_dir / "gat_model.pt")
    save_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        class_values,
        out_dir / "validation_confusion_matrix.png",
    )
    save_curve(history, out_dir / "loss_accuracy.png")
    base_predictions = np.asarray(
        [
            base_by_sample.get(int(index), -1)
            for index in validation_indices
        ],
        dtype=np.int64,
    )
    base_metrics = {
        "accuracy": float(
            (base_predictions == labels_raw[validation_indices]).mean()
        )
    }
    details = {
        "parameters": int(parameter_count),
        "train_nodes": int(len(train_indices)),
        "validation_nodes": int(len(validation_indices)),
        "directed_train_edges": int(train_edges.shape[1]),
        "directed_validation_edges": int(validation_edges.shape[1]),
        "best_epoch": int(best_epoch),
        "actual_epochs": int(len(history)),
        "best_train_loss": float(best_loss),
        "validation_metrics": metrics,
        "base_validation_accuracy": base_metrics["accuracy"],
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "parameters": parameter_count,
                "best_epoch": best_epoch,
                "actual_epochs": len(history),
                "validation_accuracy": metrics["accuracy"],
                "validation_balanced_accuracy": metrics[
                    "balanced_accuracy"
                ],
                "validation_macro_f1": metrics["macro_f1"],
                "base_validation_accuracy": base_metrics["accuracy"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
