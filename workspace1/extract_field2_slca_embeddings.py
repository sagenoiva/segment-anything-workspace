#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract frozen pre-classifier SLCA embeddings for GAT training."""

import argparse
from pathlib import Path

import numpy as np
import torch

from train_field2_mlp import Standardizer
from train_field2_sam_multilevel_slca import SLCAMultiLevelFusion


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=(
            r"workspace21_sam_multilevel"
            r"\train_features\multilevel_features.npz"
        ),
    )
    parser.add_argument(
        "--model",
        default=(
            r"workspace21_sam_multilevel"
            r"\model_no_mixup\slca_multilevel.pt"
        ),
    )
    parser.add_argument(
        "--out",
        default=r"workspace27_sam_gat\embeddings\train_embeddings.npz",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    checkpoint = torch.load(
        args.model,
        map_location="cpu",
        weights_only=False,
    )
    model = SLCAMultiLevelFusion(
        source_dims=checkpoint["source_dims"],
        num_classes=checkpoint["num_classes"],
        token_dim=checkpoint["token_dim"],
        hsi_mode=checkpoint.get("hsi_mode", "separate"),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    standardizer = Standardizer(
        checkpoint["standardizer_mean"],
        checkpoint["standardizer_scale"],
    )
    data = np.load(args.data)
    features = np.clip(
        standardizer.transform(
            data["features"].astype(np.float32)
        ),
        -8.0,
        8.0,
    ).astype(np.float32)
    embedding_rows = []
    weights_rows = []
    with torch.no_grad():
        for start in range(0, len(features), args.batch_size):
            batch = torch.from_numpy(
                features[start : start + args.batch_size]
            ).to(device)
            embedding, weights = model.encode(batch)
            embedding_rows.append(embedding.cpu().numpy())
            weights_rows.append(weights.cpu().numpy())
    embeddings = np.concatenate(embedding_rows).astype(np.float32)
    source_attention = np.concatenate(weights_rows).astype(np.float32)
    payload = {
        "embeddings": embeddings,
        "source_attention": source_attention,
        "mask_ids": data["mask_ids"],
        "tile_indices": data["tile_indices"],
        "tile_names": data["tile_names"],
    }
    for key in (
        "labels",
        "group_ids",
        "soft_labels",
        "class_values",
        "coverage",
    ):
        if key in data:
            payload[key] = data[key]
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **payload)
    print(
        {
            "output": str(output.resolve()),
            "samples": int(len(embeddings)),
            "embedding_dim": int(embeddings.shape[1]),
        }
    )


if __name__ == "__main__":
    main()
