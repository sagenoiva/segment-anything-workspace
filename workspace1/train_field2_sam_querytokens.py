#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train mask-local learnable query tokens over multi-level SAM features."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_field2_amg_hsi_improved import (
    class_weights,
    grouped_stratified_split,
    set_seed,
)
from train_field2_mlp import (
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


LAYER_NAMES = (
    "patch",
    "block01",
    "block08",
    "block16",
    "block24",
    "block32",
    "neck",
)


class RaggedTokenDataset(Dataset):
    def __init__(
        self,
        tokens,
        cell_weights,
        cell_indices,
        offsets,
        hsi_features,
        labels,
        soft_labels,
        indices,
    ):
        self.tokens = tokens
        self.cell_weights = cell_weights
        self.cell_indices = cell_indices
        self.offsets = offsets
        self.hsi_features = hsi_features
        self.labels = labels
        self.soft_labels = soft_labels
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = int(self.indices[position])
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        return {
            "tokens": torch.from_numpy(
                self.tokens[start:end].astype(np.float32)
            ),
            "weights": torch.from_numpy(
                self.cell_weights[start:end]
            ),
            "cell_indices": torch.from_numpy(
                self.cell_indices[start:end]
            ),
            "hsi": torch.from_numpy(self.hsi_features[index]),
            "label": int(self.labels[index]),
            "soft_label": torch.from_numpy(self.soft_labels[index]),
            "sample_index": index,
        }


def collate_token_batch(items):
    max_cells = max(len(item["tokens"]) for item in items)
    batch_size = len(items)
    layer_count = items[0]["tokens"].shape[1]
    token_dim = items[0]["tokens"].shape[2]
    tokens = torch.zeros(
        batch_size,
        max_cells,
        layer_count,
        token_dim,
        dtype=torch.float32,
    )
    weights = torch.ones(batch_size, max_cells, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_cells, dtype=torch.bool)
    cell_indices = torch.full(
        (batch_size, max_cells),
        -1,
        dtype=torch.int32,
    )
    for batch_index, item in enumerate(items):
        count = len(item["tokens"])
        tokens[batch_index, :count] = item["tokens"]
        weights[batch_index, :count] = item["weights"]
        cell_indices[batch_index, :count] = item["cell_indices"]
        mask[batch_index, :count] = True
    return {
        "tokens": tokens,
        "weights": weights,
        "mask": mask,
        "cell_indices": cell_indices,
        "hsi": torch.stack([item["hsi"] for item in items]),
        "label": torch.tensor(
            [item["label"] for item in items],
            dtype=torch.long,
        ),
        "soft_label": torch.stack(
            [item["soft_label"] for item in items]
        ),
        "sample_index": torch.tensor(
            [item["sample_index"] for item in items],
            dtype=torch.long,
        ),
    }


class MaskedQueryAttention(nn.Module):
    def __init__(self, token_dim, num_heads):
        super().__init__()
        if token_dim % num_heads:
            raise ValueError("token_dim must be divisible by num_heads")
        self.token_dim = token_dim
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.query_projection = nn.Linear(token_dim, token_dim)
        self.key_projection = nn.Linear(token_dim, token_dim)
        self.value_projection = nn.Linear(token_dim, token_dim)
        self.output_projection = nn.Linear(token_dim, token_dim)

    def forward(self, spatial, queries, mask, weights):
        batch_size, cell_count, _ = spatial.shape
        query_count = queries.shape[1]
        query = self.query_projection(queries).view(
            batch_size,
            query_count,
            self.num_heads,
            self.head_dim,
        )
        key = self.key_projection(spatial).view(
            batch_size,
            cell_count,
            self.num_heads,
            self.head_dim,
        )
        value = self.value_projection(spatial).view(
            batch_size,
            cell_count,
            self.num_heads,
            self.head_dim,
        )
        scores = torch.einsum(
            "bqhd,bthd->bhqt",
            query,
            key,
        ) * self.scale
        scores = scores + torch.log(
            weights.clamp_min(1e-6)
        )[:, None, None, :]
        scores = scores.masked_fill(
            ~mask[:, None, None, :],
            torch.finfo(scores.dtype).min,
        )
        attention = torch.softmax(scores, dim=-1)
        output = torch.einsum(
            "bhqt,bthd->bqhd",
            attention,
            value,
        ).reshape(batch_size, query_count, self.token_dim)
        output = self.output_projection(output)
        return output, attention.mean(dim=1)


class QueryTokenSLCA(nn.Module):
    def __init__(
        self,
        layer_count=7,
        token_dim=128,
        queries_per_layer=4,
        global_queries=4,
        num_heads=4,
        num_classes=12,
        hsi_mode="separate",
    ):
        super().__init__()
        self.layer_count = layer_count
        self.token_dim = token_dim
        self.queries_per_layer = queries_per_layer
        self.global_queries = global_queries
        self.hsi_mode = hsi_mode
        self.layer_norm = nn.LayerNorm(token_dim)
        self.layer_attention = nn.ModuleList(
            [
                MaskedQueryAttention(token_dim, num_heads)
                for _ in range(layer_count)
            ]
        )
        self.row_queries = nn.Parameter(
            torch.randn(
                layer_count,
                queries_per_layer,
                token_dim,
            )
            * 0.02
        )
        self.layer_embedding = nn.Parameter(
            torch.randn(1, layer_count, 1, token_dim) * 0.02
        )
        self.query_embedding = nn.Parameter(
            torch.randn(1, 1, queries_per_layer, token_dim) * 0.02
        )
        self.source_attention = nn.MultiheadAttention(
            token_dim,
            num_heads,
            dropout=0.10,
            batch_first=True,
        )
        self.source_norm = nn.LayerNorm(token_dim)
        self.source_ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(token_dim * 2, token_dim),
        )
        self.source_ffn_norm = nn.LayerNorm(token_dim)
        self.global_query_tokens = nn.Parameter(
            torch.randn(1, global_queries, token_dim) * 0.02
        )
        self.global_attention = nn.MultiheadAttention(
            token_dim,
            num_heads,
            dropout=0.10,
            batch_first=True,
        )
        self.global_norm = nn.LayerNorm(token_dim)
        self.hsi_branch = (
            nn.Sequential(
                nn.Linear(144, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(256, token_dim),
                nn.GELU(),
                nn.Dropout(0.25),
            )
            if hsi_mode == "separate"
            else None
        )
        fusion_dim = global_queries * token_dim
        if hsi_mode == "separate":
            fusion_dim += token_dim
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, tokens, mask, weights, hsi):
        layer_outputs = []
        layer_attentions = []
        for layer_index in range(self.layer_count):
            spatial = self.layer_norm(tokens[:, :, layer_index, :])
            query = self.row_queries[layer_index].unsqueeze(0).expand(
                tokens.shape[0],
                -1,
                -1,
            )
            output, attention = self.layer_attention[layer_index](
                spatial,
                query,
                mask,
                weights,
            )
            layer_outputs.append(output)
            layer_attentions.append(attention)
        source_tokens = torch.stack(layer_outputs, dim=1)
        source_tokens = (
            source_tokens
            + self.layer_embedding
            + self.query_embedding
        )
        flattened = source_tokens.reshape(
            tokens.shape[0],
            self.layer_count * self.queries_per_layer,
            self.token_dim,
        )
        normalized = self.source_norm(flattened)
        attended, _ = self.source_attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        flattened = flattened + attended
        flattened = flattened + self.source_ffn(
            self.source_ffn_norm(flattened)
        )
        global_query = self.global_query_tokens.expand(
            tokens.shape[0],
            -1,
            -1,
        )
        global_output, global_attention = self.global_attention(
            global_query,
            self.global_norm(flattened),
            self.global_norm(flattened),
            need_weights=True,
        )
        global_attention = global_attention.mean(dim=1)
        global_attention = global_attention / global_attention.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1e-8)
        fused = [
            global_output.reshape(tokens.shape[0], -1),
        ]
        if self.hsi_mode == "separate":
            fused.append(self.hsi_branch(hsi))
        fused = torch.cat(fused, dim=1)
        fused = fused * self.gate(fused)
        logits = self.classifier(fused)
        return {
            "logits": logits,
            "layer_attention": torch.stack(layer_attentions, dim=1),
            "global_attention": global_attention,
        }

    def query_diversity_loss(self):
        normalized = functional.normalize(
            self.row_queries,
            dim=-1,
        )
        similarity = torch.matmul(
            normalized,
            normalized.transpose(-1, -2),
        )
        if self.queries_per_layer <= 1:
            return self.row_queries.sum() * 0.0
        identity = torch.eye(
            self.queries_per_layer,
            device=similarity.device,
        )
        return (similarity * (1.0 - identity)).pow(2).mean()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=(
            r"workspace22_sam_querytokens"
            r"\train_features\query_token_features.npz"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace22_sam_querytokens\model",
    )
    parser.add_argument("--hsi-mode", choices=["separate", "none"], default="separate")
    parser.add_argument("--queries-per-layer", type=int, default=4)
    parser.add_argument("--global-queries", type=int, default=4)
    parser.add_argument("--token-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=140)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--diversity-weight", type=float, default=0.01)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def evaluate(model, loader, device, class_values):
    model.eval()
    prediction_rows = []
    probability_rows = []
    attention_rows = []
    sample_rows = []
    with torch.no_grad():
        for batch in loader:
            outputs = model(
                batch["tokens"].to(device),
                batch["mask"].to(device),
                batch["weights"].to(device),
                batch["hsi"].to(device),
            )
            probabilities = torch.softmax(
                outputs["logits"],
                dim=1,
            ).cpu().numpy()
            probability_rows.append(probabilities)
            prediction_rows.extend(
                probabilities.argmax(axis=1).tolist()
            )
            global_attention = outputs["global_attention"].view(
                len(batch["label"]),
                model.layer_count,
                model.queries_per_layer,
            )
            attention_rows.append(
                global_attention
                .sum(dim=2)
                .cpu()
                .numpy()
            )
            sample_rows.extend(batch["sample_index"].tolist())
    predictions = np.asarray(prediction_rows, dtype=np.int64)
    probabilities = np.concatenate(probability_rows)
    attention = np.concatenate(attention_rows)
    return (
        predictions,
        probabilities,
        attention,
        np.asarray(sample_rows, dtype=np.int64),
    )


def save_curve(history, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history])
    axes[0].set_title("Query-token training loss")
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
        raise ValueError("train/validation group overlap")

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
    model = QueryTokenSLCA(
        layer_count=tokens.shape[1],
        token_dim=args.token_dim,
        queries_per_layer=args.queries_per_layer,
        global_queries=args.global_queries,
        num_classes=len(class_values),
        hsi_mode=args.hsi_mode,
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
        f"parameters={parameter_count}, train={len(train_indices)}, "
        f"validation={len(validation_indices)}, "
        f"layers={tokens.shape[1]}, token_dim={tokens.shape[2]}, "
        f"queries_per_layer={args.queries_per_layer}"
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
        predictions, probabilities, attention, sample_indices = evaluate(
            model,
            validation_loader,
            device,
            class_values,
        )
        sample_to_position = {
            int(sample): position
            for position, sample in enumerate(
                validation_indices.tolist()
            )
        }
        ordered_predictions = np.zeros(
            len(validation_indices),
            dtype=np.int64,
        )
        for row_index, sample_index in enumerate(sample_indices.tolist()):
            ordered_predictions[
                sample_to_position[int(sample_index)]
            ] = predictions[row_index]
        metrics = multiclass_metrics(
            labels[validation_indices],
            ordered_predictions,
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
            best_train_loss = row["train_loss"]
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch={epoch} loss={row['train_loss']:.4f} "
                f"val_acc={metrics['accuracy']:.4f} "
                f"val_bal={metrics['balanced_accuracy']:.4f} "
                f"val_f1={metrics['macro_f1']:.4f}"
            )
        if stale >= args.patience:
            break

    model.load_state_dict(best_state)
    predictions, probabilities, attention, sample_indices = evaluate(
        model,
        validation_loader,
        device,
        class_values,
    )
    sample_to_position = {
        int(sample): position
        for position, sample in enumerate(validation_indices.tolist())
    }
    ordered_predictions = np.zeros(
        len(validation_indices),
        dtype=np.int64,
    )
    ordered_probabilities = np.zeros(
        (len(validation_indices), len(class_values)),
        dtype=np.float32,
    )
    ordered_attention = np.zeros(
        (len(validation_indices), tokens.shape[1]),
        dtype=np.float32,
    )
    for row_index, sample_index in enumerate(sample_indices.tolist()):
        position = sample_to_position[int(sample_index)]
        ordered_predictions[position] = predictions[row_index]
        ordered_probabilities[position] = probabilities[row_index]
        ordered_attention[position] = attention[row_index]
    metrics = multiclass_metrics(
        labels[validation_indices],
        ordered_predictions,
        class_values,
    )
    predicted_categories = np.asarray(
        [class_values[int(index)] for index in ordered_predictions],
        dtype=np.int64,
    )
    validation_categories = category_values[validation_indices]
    confidence = ordered_probabilities[
        np.arange(len(ordered_predictions)),
        ordered_predictions,
    ]
    normalized_queries = functional.normalize(
        model.row_queries.detach(),
        dim=-1,
    )
    query_similarity = torch.matmul(
        normalized_queries,
        normalized_queries.transpose(-1, -2),
    ).cpu().numpy()
    query_diversity = {}
    for layer_index, layer_name in enumerate(LAYER_NAMES):
        matrix = query_similarity[layer_index]
        off_diagonal = matrix[
            ~np.eye(matrix.shape[0], dtype=bool)
        ]
        query_diversity[layer_name] = {
            "mean_cosine": float(off_diagonal.mean()),
            "max_abs_cosine": float(np.abs(off_diagonal).max()),
        }

    checkpoint = {
        "state_dict": model.state_dict(),
        "architecture": "sam_query_tokens_slca",
        "layer_names": list(LAYER_NAMES),
        "layer_count": int(tokens.shape[1]),
        "token_dim": args.token_dim,
        "queries_per_layer": args.queries_per_layer,
        "global_queries": args.global_queries,
        "hsi_mode": args.hsi_mode,
        "num_classes": len(class_values),
        "class_values": class_values,
        "parameter_count": parameter_count,
        "hsi_standardizer_mean": hsi_standardizer.mean,
        "hsi_standardizer_scale": hsi_standardizer.scale,
        "best_epoch": best_epoch,
    }
    torch.save(checkpoint, out_dir / "query_token_slca.pt")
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
                "tile_index",
                "mask_id",
                "group_id",
                "category",
            ]
        )
        train_set = set(train_indices.tolist())
        for index in range(len(labels)):
            writer.writerow(
                [
                    index,
                    "training" if index in train_set else "validation",
                    int(tile_indices[index]),
                    int(mask_ids[index]),
                    int(group_ids[index]),
                    int(category_values[index]),
                ]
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
                "split",
                "tile_index",
                "mask_id",
                "true_category",
                "predicted_category",
                "confidence",
                *[f"layer_attention_{name}" for name in LAYER_NAMES],
            ]
        )
        for position, sample_index in enumerate(validation_indices):
            writer.writerow(
                [
                    int(sample_index),
                    "validation",
                    int(tile_indices[sample_index]),
                    int(mask_ids[sample_index]),
                    int(validation_categories[position]),
                    int(predicted_categories[position]),
                    float(confidence[position]),
                    *[
                        float(value)
                        for value in ordered_attention[position]
                    ],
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
    save_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        class_values,
        out_dir / "validation_confusion_matrix.png",
    )
    save_curve(history, out_dir / "loss_accuracy.png")
    (out_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    details = {
        "architecture": "sam_query_tokens_slca",
        "layer_names": list(LAYER_NAMES),
        "token_dim": args.token_dim,
        "queries_per_layer": args.queries_per_layer,
        "global_queries": args.global_queries,
        "parameters": parameter_count,
        "hsi_mode": args.hsi_mode,
        "training_masks": int(len(train_indices)),
        "validation_masks": int(len(validation_indices)),
        "training_groups": int(len(train_groups)),
        "validation_groups": int(len(validation_groups)),
        "split_rows": split_rows,
        "best_epoch": int(best_epoch),
        "actual_epochs": int(len(history)),
        "best_train_loss": float(best_train_loss),
        "validation_metrics": metrics,
        "mean_layer_attention": {
            name: float(value)
            for name, value in zip(
                LAYER_NAMES,
                ordered_attention.mean(axis=0),
            )
        },
        "query_diversity": query_diversity,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "parameters": parameter_count,
                "best_epoch": best_epoch,
                "actual_epochs": len(history),
                "validation_accuracy": round(metrics["accuracy"], 6),
                "validation_balanced_accuracy": round(
                    metrics["balanced_accuracy"],
                    6,
                ),
                "validation_macro_f1": round(metrics["macro_f1"], 6),
                "mean_layer_attention": details["mean_layer_attention"],
                "query_diversity": query_diversity,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
