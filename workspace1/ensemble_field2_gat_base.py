#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Select a validation-only GAT/base ensemble and apply it to p4."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
import torch

from train_field2_mlp import Standardizer, multiclass_metrics
from train_field2_sam_gat import SparseGATClassifier, subgraph
from train_field2_sam_multilevel_slca import SLCAMultiLevelFusion


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-graph",
        default=r"workspace27_sam_gat\graphs\train_graph.npz",
    )
    parser.add_argument(
        "--test-graph",
        default=r"workspace27_sam_gat\graphs\test_graph.npz",
    )
    parser.add_argument(
        "--base-model",
        default=(
            r"workspace21_sam_multilevel"
            r"\model_no_mixup\slca_multilevel.pt"
        ),
    )
    parser.add_argument(
        "--gat-model",
        default=r"workspace27_sam_gat\model\gat_model.pt",
    )
    parser.add_argument(
        "--split",
        default=(
            r"workspace21_sam_multilevel"
            r"\model_no_mixup\split_assignments.csv"
        ),
    )
    parser.add_argument(
        "--base-test-probabilities",
        default=(
            r"workspace21_sam_multilevel"
            r"\test_prediction_no_mixup\mask_probabilities.csv"
        ),
    )
    parser.add_argument(
        "--gat-test-probabilities",
        default=(
            r"workspace27_sam_gat"
            r"\test_prediction\mask_probabilities.csv"
        ),
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace13_train_test\test_input",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace27_sam_gat\ensemble",
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def write_raster(path, array, profile):
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array, 1)


def main():
    args = parse_args()
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    graph = np.load(args.train_graph)
    embeddings = graph["embeddings"].astype(np.float32)
    labels_raw = graph["labels"].astype(np.int64)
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
    split_values = pd.read_csv(args.split)["split"].to_numpy()
    validation_indices = np.where(split_values == "validation")[0]

    base_checkpoint = torch.load(
        args.base_model,
        map_location="cpu",
        weights_only=False,
    )
    base_model = SLCAMultiLevelFusion(
        source_dims=base_checkpoint["source_dims"],
        num_classes=base_checkpoint["num_classes"],
        token_dim=base_checkpoint["token_dim"],
        hsi_mode=base_checkpoint.get("hsi_mode", "separate"),
    ).to(device)
    base_model.load_state_dict(base_checkpoint["state_dict"])
    base_model.eval()
    with torch.no_grad():
        base_logits = base_model.head(
            torch.from_numpy(
                embeddings[validation_indices]
            ).to(device)
        )
        base_validation_probabilities = torch.softmax(
            base_logits,
            dim=1,
        ).cpu().numpy()

    gat_checkpoint = torch.load(
        args.gat_model,
        map_location="cpu",
        weights_only=False,
    )
    gat = SparseGATClassifier(
        input_dim=gat_checkpoint["input_dim"],
        num_classes=gat_checkpoint["num_classes"],
        hidden_dim=gat_checkpoint["hidden_dim"],
        heads=gat_checkpoint["heads"],
        dropout=0.30,
    ).to(device)
    gat.load_state_dict(gat_checkpoint["state_dict"])
    gat.eval()
    gat_standardizer = Standardizer(
        gat_checkpoint["standardizer_mean"],
        gat_checkpoint["standardizer_scale"],
    )
    val_features = np.clip(
        gat_standardizer.transform(
            embeddings[validation_indices]
        ),
        -8.0,
        8.0,
    ).astype(np.float32)
    edge_index = graph["edge_index"].astype(np.int64)
    edge_weight = graph["edge_weight"].astype(np.float32)
    val_edges, val_weights = subgraph(
        edge_index,
        edge_weight,
        validation_indices,
        len(labels),
    )
    with torch.no_grad():
        gat_logits = gat(
            torch.from_numpy(val_features).to(device),
            torch.from_numpy(val_edges).to(device),
            torch.from_numpy(val_weights).to(device),
        )
        gat_validation_probabilities = torch.softmax(
            gat_logits,
            dim=1,
        ).cpu().numpy()
    validation_labels = labels[validation_indices]
    rows = []
    best = None
    for gat_weight in np.arange(0.0, 1.01, 0.05):
        probabilities = (
            (1.0 - gat_weight) * base_validation_probabilities
            + gat_weight * gat_validation_probabilities
        )
        predictions = probabilities.argmax(axis=1)
        metrics = multiclass_metrics(
            validation_labels,
            predictions,
            class_values,
        )
        row = {
            "gat_weight": float(gat_weight),
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
        }
        rows.append(row)
        score = (row["macro_f1"], row["balanced_accuracy"])
        if best is None or score > best[0]:
            best = (score, row)
    selected = best[1]
    pd.DataFrame(rows).to_csv(
        out_dir / "validation_weight_search.csv",
        index=False,
    )

    base_frame = pd.read_csv(args.base_test_probabilities)
    gat_frame = pd.read_csv(args.gat_test_probabilities)
    prob_columns = [f"prob_{value}" for value in class_values]
    base_index = {
        (row.tile, int(row.mask_id)): position
        for position, row in base_frame.iterrows()
    }
    gat_index = {
        (row.tile, int(row.mask_id)): position
        for position, row in gat_frame.iterrows()
    }
    keys = list(base_index)
    if set(keys) != set(gat_index):
        raise ValueError("base/GAT test mask sets differ")
    base_probs = base_frame.loc[
        [base_index[key] for key in keys],
        prob_columns,
    ].to_numpy()
    gat_probs = gat_frame.loc[
        [gat_index[key] for key in keys],
        prob_columns,
    ].to_numpy()
    test_probs = (
        (1.0 - selected["gat_weight"]) * base_probs
        + selected["gat_weight"] * gat_probs
    )
    test_predictions = test_probs.argmax(axis=1)
    test_categories = np.asarray(
        [class_values[index] for index in test_predictions],
        dtype=np.int64,
    )
    rows_by_tile = {}
    for index, (tile, _) in enumerate(keys):
        rows_by_tile.setdefault(tile, []).append(index)
    map_dir = out_dir / "prediction_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    prediction_paths = []
    with (out_dir / "ensemble_predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "tile",
                "mask_id",
                "base_category",
                "gat_category",
                "ensemble_category",
                "confidence",
            ]
        )
        for index, key in enumerate(keys):
            writer.writerow(
                [
                    index,
                    key[0],
                    key[1],
                    int(base_frame.iloc[base_index[key]]["predicted_category"]),
                    int(gat_frame.iloc[gat_index[key]]["predicted_category"]),
                    int(test_categories[index]),
                    float(test_probs[index].max()),
                ]
            )
    for tile_name, indices in sorted(rows_by_tile.items()):
        with rasterio.open(
            Path(args.segmentation_dir)
            / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            profile = source.profile.copy()
        prediction = np.zeros(segmentation.shape, dtype=np.int16)
        for index in indices:
            mask_id = keys[index][1]
            mask = segmentation == mask_id
            if not mask.any():
                raise ValueError(f"{tile_name}: missing mask {mask_id}")
            prediction[mask] = int(test_categories[index])
        profile.update(
            driver="GTiff",
            dtype="int16",
            count=1,
            nodata=0,
            compress="deflate",
            predictor=2,
            BIGTIFF="IF_SAFER",
        )
        path = map_dir / f"{tile_name}_predicted_classes.tif"
        write_raster(path, prediction, profile)
        prediction_paths.append(path)
    datasets = [rasterio.open(path) for path in prediction_paths]
    try:
        mosaic, mosaic_transform = merge(datasets, nodata=0, method="max")
        mosaic = mosaic[0].astype(np.int16)
        profile = datasets[0].profile.copy()
        profile.update(
            transform=mosaic_transform,
            height=mosaic.shape[0],
            width=mosaic.shape[1],
            driver="GTiff",
            dtype="int16",
            count=1,
            nodata=0,
            compress="deflate",
            predictor=2,
            BIGTIFF="IF_SAFER",
        )
        write_raster(
            out_dir / "predicted_class_mosaic.tif",
            mosaic,
            profile,
        )
    finally:
        for dataset in datasets:
            dataset.close()
    details = {
        "selected_gat_weight": selected["gat_weight"],
        "base_weight": 1.0 - selected["gat_weight"],
        "selection_metrics": selected,
        "masks": len(keys),
        "predicted_counts": {
            str(value): int(count)
            for value, count in sorted(
                Counter(test_categories.tolist()).items()
            )
        },
    }
    (out_dir / "ensemble_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
