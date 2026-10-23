#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build selected-band HSI tensors for class-1/class-3 experiments."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


CONFIGS = {
    "top3_mean": {
        "bands": [43, 41, 44],
        "feature_kind": "mean",
    },
    "top6_mean_std": {
        "bands": [43, 41, 44, 40, 39, 38],
        "feature_kind": "mean_std",
    },
    "top12_mean_std": {
        "bands": [43, 41, 44, 40, 39, 38, 45, 37, 36, 35, 34, 33],
        "feature_kind": "mean_std",
    },
    "all72_mean_std": {
        "bands": list(range(1, 73)),
        "feature_kind": "mean_std",
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=r"workspace15_final\train_dataset\mask_features.npz",
    )
    parser.add_argument(
        "--split",
        default=(
            r"workspace21_sam_multilevel"
            r"\model_no_mixup\split_assignments.csv"
        ),
    )
    parser.add_argument(
        "--soft-targets",
        default=r"workspace15_final\train_dataset\soft_targets.npz",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace24_hsi_13_refine\tensors",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data = np.load(args.data)
    soft_data = np.load(args.soft_targets)
    features = data["hyperspectral_features"].astype(np.float32)
    labels = data["labels"].astype(np.int16)
    mask_ids = data["mask_ids"].astype(np.int32)
    tile_indices = data["tile_indices"].astype(np.int16)
    coverage = data["coverage"].astype(np.float32)
    soft = soft_data["soft_labels"].astype(np.float32)
    selected = np.isin(labels, [1, 3])
    split_frame = pd.read_csv(args.split)
    split_values = split_frame["split"].to_numpy()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for name, config in CONFIGS.items():
        band_indices = np.asarray(config["bands"], dtype=np.int64) - 1
        parts = [features[:, band_indices]]
        if config["feature_kind"] == "mean_std":
            parts.append(features[:, 72 + band_indices])
        tensor = np.concatenate(parts, axis=1)[selected]
        output = out_dir / f"{name}.npz"
        np.savez_compressed(
            output,
            features=tensor.astype(np.float32),
            labels=labels[selected],
            binary_labels=(labels[selected] == 3).astype(np.int8),
            split=split_values[selected].astype("U10"),
            mask_ids=mask_ids[selected],
            tile_indices=tile_indices[selected],
            coverage=coverage[selected],
            soft_labels=soft[selected],
            soft_class_values=soft_data["class_values"],
            selected_bands=np.asarray(config["bands"], dtype=np.int16),
            feature_kind=np.asarray([config["feature_kind"]]),
        )
        summaries[name] = {
            "path": str(output.resolve()),
            "samples": int(tensor.shape[0]),
            "input_dim": int(tensor.shape[1]),
            "bands": config["bands"],
            "feature_kind": config["feature_kind"],
        }
    (out_dir / "tensor_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
