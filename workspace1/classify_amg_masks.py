#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Classify existing AMG segmentation masks with the trained mask MLP."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
import torch

from train_mask_mlp import MaskMLP, Standardizer


SELECTED_TILES = [
    "tile_r004_c006",
    "tile_r004_c007",
    "tile_r004_c008",
    "tile_r004_c009",
    "tile_r005_c004",
    "tile_r005_c005",
    "tile_r005_c006",
    "tile_r005_c007",
    "tile_r005_c008",
    "tile_r005_c009",
    "tile_r006_c004",
    "tile_r006_c005",
    "tile_r006_c006",
    "tile_r006_c007",
    "tile_r006_c008",
    "tile_r006_c009",
    "tile_r008_c004",
    "tile_r008_c005",
    "tile_r008_c006",
    "tile_r007_c004",
    "tile_r007_c005",
    "tile_r007_c006",
    "tile_r007_c007",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--segmentation-dir",
        default=r"output_mask\band4_10m",
    )
    parser.add_argument(
        "--model",
        default=r"workspace1\gt_mask_mlp\mlp_binary.pt",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Temporary classification JSON.",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--tiles",
        nargs="+",
        default=None,
        help="Optional tile names. Defaults to the built-in selected list.",
    )
    return parser.parse_args()


def pool_feature(feature_map, mask, cells_per_side=64):
    height, width = mask.shape
    block_h = height // cells_per_side
    block_w = width // cells_per_side
    coverage = mask.reshape(
        cells_per_side,
        block_h,
        cells_per_side,
        block_w,
    ).mean(axis=(1, 3), dtype=np.float32)
    active = coverage > 0
    if not active.any():
        return None

    rows, cols = np.nonzero(active)
    cell_features = feature_map[:, rows, cols].T
    weights = coverage[rows, cols]
    weights = weights / weights.sum()
    feature_mean = np.sum(cell_features * weights[:, None], axis=0)
    feature_max = cell_features.max(axis=0)
    return (
        feature_mean.astype(np.float32),
        feature_max.astype(np.float32),
    )


def main():
    args = parse_args()
    segmentation_dir = Path(args.segmentation_dir)
    checkpoint = torch.load(
        args.model,
        map_location="cpu",
        weights_only=False,
    )
    model = MaskMLP(checkpoint["input_dim"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    standardizer = Standardizer(
        checkpoint["standardizer_mean"],
        checkpoint["standardizer_scale"],
    )

    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(checkpoint["threshold"])
    )
    output = {
        "model": str(Path(args.model)),
        "threshold": threshold,
        "feature_mode": checkpoint["feature_mode"],
        "tiles": {},
    }
    total_masks = 0
    total_farmland = 0

    with torch.no_grad():
        tile_names = args.tiles if args.tiles is not None else SELECTED_TILES
        for tile_name in tile_names:
            segmentation = tifffile.imread(
                segmentation_dir / f"{tile_name}_segmentation.tif"
            )
            if segmentation.ndim == 3:
                segmentation = segmentation[0]
            feature_map = np.load(
                segmentation_dir / f"{tile_name}_features.npy"
            )[0].astype(np.float32)

            mask_ids = [
                int(value)
                for value in np.unique(segmentation)
                if value >= 0
            ]
            feature_mean_rows = []
            feature_max_rows = []
            valid_mask_ids = []
            for mask_id in mask_ids:
                mask = segmentation == mask_id
                pooled = pool_feature(feature_map, mask)
                if pooled is None:
                    continue
                feature_mean, feature_max = pooled
                feature_mean_rows.append(feature_mean)
                feature_max_rows.append(feature_max)
                valid_mask_ids.append(mask_id)

            if feature_mean_rows:
                if checkpoint["feature_mode"] == "mean_max":
                    features = np.concatenate(
                        [
                            np.stack(feature_mean_rows),
                            np.stack(feature_max_rows),
                        ],
                        axis=1,
                    )
                else:
                    features = np.stack(feature_mean_rows)
                features = standardizer.transform(features)
                logits = model(torch.from_numpy(features))
                probabilities = torch.softmax(logits, dim=1)[:, 1].numpy()
            else:
                probabilities = np.empty(0, dtype=np.float32)

            records = []
            for mask_id, probability in zip(valid_mask_ids, probabilities):
                class_id = int(probability >= threshold)
                records.append(
                    {
                        "mask_id": int(mask_id),
                        "probability_farmland": float(probability),
                        "class_id": class_id,
                        "class_name": "farmland" if class_id else "other",
                        "area_px": int((segmentation == mask_id).sum()),
                    }
                )
            output["tiles"][tile_name] = records
            tile_farmland = sum(record["class_id"] for record in records)
            total_masks += len(records)
            total_farmland += tile_farmland
            print(
                f"{tile_name}: masks={len(records)}, "
                f"farmland={tile_farmland}, other={len(records) - tile_farmland}"
            )

    output["summary"] = {
        "tiles": len(args.tiles if args.tiles is not None else SELECTED_TILES),
        "masks": total_masks,
        "farmland": total_farmland,
        "other": total_masks - total_farmland,
    }
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(output["summary"], ensure_ascii=False, indent=2))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
