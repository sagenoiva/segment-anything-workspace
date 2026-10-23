#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build sparse mask-local spatial tokens for learnable query pooling."""

import argparse
import json
import os
from pathlib import Path

_PROJ_DATA = (
    Path(__file__).resolve().parents[1]
    / ".venv"
    / "Lib"
    / "site-packages"
    / "rasterio"
    / "proj_data"
)
if _PROJ_DATA.exists():
    os.environ["PROJ_LIB"] = str(_PROJ_DATA)
    os.environ["PROJ_DATA"] = str(_PROJ_DATA)

import numpy as np
import rasterio
import torch
import torch.nn.functional as functional

from build_field2_sam_multilevel_features import (
    GRID_SIZE,
    SAM_CHECKPOINT,
    SAM_LEVELS,
    encode_sam_levels,
    mask_to_grid,
    read_sam_rgb,
)
from segment_anything import sam_model_registry


PROJECTION_DIM = 128
MAX_MASK_TOKENS = 256
PROJECTION_SEED = 20261022


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "test"], required=True)
    parser.add_argument("--tile-dir", default=r"output\band4_10m")
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace15_final\train_input",
    )
    parser.add_argument(
        "--data",
        default=r"workspace15_final\train_dataset\mask_features.npz",
    )
    parser.add_argument(
        "--summary",
        default=r"workspace15_final\train_dataset\dataset_summary.json",
    )
    parser.add_argument(
        "--soft-targets",
        default=r"workspace15_final\train_dataset\soft_targets.npz",
    )
    parser.add_argument(
        "--prior-features",
        default=(
            r"workspace21_sam_multilevel"
            r"\test_features\multilevel_features.npz"
        ),
    )
    parser.add_argument(
        "--out",
        default=(
            r"workspace22_sam_querytokens"
            r"\train_features\query_token_features.npz"
        ),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-tiles", type=int, default=0)
    return parser.parse_args()


def build_projection(input_dim, level_index):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(PROJECTION_SEED + level_index)
    projection = torch.randn(
        input_dim,
        PROJECTION_DIM,
        generator=generator,
    ) / np.sqrt(input_dim)
    return projection.float()


def get_projections(level_maps, device):
    projections = {}
    for index, level_name in enumerate(SAM_LEVELS):
        input_dim = int(level_maps[level_name].shape[-1])
        projections[level_name] = build_projection(
            input_dim,
            index,
        ).to(device)
    return projections


def project_level_maps(level_maps, projections, device):
    projected = {}
    for level_name in SAM_LEVELS:
        values = torch.from_numpy(
            level_maps[level_name].reshape(
                GRID_SIZE * GRID_SIZE,
                -1,
            )
        ).to(device)
        values = functional.layer_norm(
            values,
            (values.shape[1],),
        )
        values = values @ projections[level_name]
        projected[level_name] = (
            values.reshape(
                GRID_SIZE,
                GRID_SIZE,
                PROJECTION_DIM,
            )
            .cpu()
            .numpy()
            .astype(np.float32)
        )
    return projected


def select_grid_cells(mask):
    rows, cols, weights = mask_to_grid(mask)
    flat_indices = rows * GRID_SIZE + cols
    order = np.argsort(flat_indices)
    rows = rows[order]
    cols = cols[order]
    weights = weights[order]
    if len(rows) > MAX_MASK_TOKENS:
        keep = np.linspace(
            0,
            len(rows) - 1,
            MAX_MASK_TOKENS,
            dtype=np.int64,
        )
        rows = rows[keep]
        cols = cols[keep]
        weights = weights[keep]
    return rows, cols, weights


def tokens_for_mask(projected_maps, mask):
    rows, cols, weights = select_grid_cells(mask)
    tokens = np.stack(
        [
            projected_maps[level_name][rows, cols]
            for level_name in SAM_LEVELS
        ],
        axis=1,
    ).astype(np.float32)
    cell_indices = (
        rows.astype(np.int32) * GRID_SIZE
        + cols.astype(np.int32)
    )
    return (
        tokens,
        weights.astype(np.float32),
        cell_indices,
    )


def append_mask_record(
    tokens_rows,
    weight_rows,
    index_rows,
    offsets,
    projected_maps,
    mask,
):
    tokens, weights, indices = tokens_for_mask(
        projected_maps,
        mask,
    )
    tokens_rows.append(tokens)
    weight_rows.append(weights)
    index_rows.append(indices)
    offsets.append(offsets[-1] + len(tokens))


def build_train(args, encoder, device):
    data = np.load(args.data)
    soft_data = np.load(args.soft_targets)
    summary = json.loads(
        Path(args.summary).read_text(encoding="utf-8")
    )
    tile_names = summary["tiles"]
    labels = data["labels"].astype(np.int64)
    group_ids = data["group_ids"].astype(np.int64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    hsi_features = data["hyperspectral_features"].astype(np.float32)
    soft_labels = soft_data["soft_labels"].astype(np.float32)
    class_values = np.asarray(
        soft_data["class_values"],
        dtype=np.int16,
    )

    indices_by_tile = {}
    for index, tile_index in enumerate(tile_indices.tolist()):
        indices_by_tile.setdefault(int(tile_index), []).append(index)
    tile_items = sorted(indices_by_tile.items())
    if args.max_tiles:
        tile_items = tile_items[: args.max_tiles]

    token_rows_by_mask = [None] * len(labels)
    weight_rows_by_mask = [None] * len(labels)
    index_rows_by_mask = [None] * len(labels)
    for tile_index, indices in tile_items:
        tile_name = tile_names[tile_index]
        image, image_crs, image_transform, height, width = read_sam_rgb(
            Path(args.tile_dir) / f"{tile_name}.tif"
        )
        with rasterio.open(
            Path(args.segmentation_dir)
            / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
            if (
                source.crs != image_crs
                or source.height != height
                or source.width != width
                or source.transform != image_transform
            ):
                raise ValueError(f"{tile_name}: geographic mismatch")
        level_maps = encode_sam_levels(encoder, image)
        projections = get_projections(level_maps, device)
        projected_maps = project_level_maps(
            level_maps,
            projections,
            device,
        )
        for index in indices:
            mask = segmentation == int(mask_ids[index])
            if not mask.any():
                raise ValueError(
                    f"{tile_name}: missing mask {int(mask_ids[index])}"
                )
            tokens, weights, cell_indices = tokens_for_mask(
                projected_maps,
                mask,
            )
            token_rows_by_mask[index] = tokens
            weight_rows_by_mask[index] = weights
            index_rows_by_mask[index] = cell_indices
        print(
            f"{tile_name}: {len(indices)} masks, "
            f"mean_tokens="
            f"{np.mean([len(token_rows_by_mask[i]) for i in indices]):.2f}"
        )
        del level_maps, projected_maps, projections
        torch.cuda.empty_cache()

    processed_indices = [
        index
        for index, value in enumerate(token_rows_by_mask)
        if value is not None
    ]
    offsets = np.zeros(len(processed_indices) + 1, dtype=np.int64)
    for output_index, index in enumerate(processed_indices):
        offsets[output_index + 1] = (
            offsets[output_index] + len(token_rows_by_mask[index])
        )
    return {
        "tokens": np.concatenate(
            [token_rows_by_mask[index] for index in processed_indices]
        ).astype(np.float16),
        "cell_weights": np.concatenate(
            [weight_rows_by_mask[index] for index in processed_indices]
        ).astype(np.float32),
        "cell_indices": np.concatenate(
            [index_rows_by_mask[index] for index in processed_indices]
        ).astype(np.int32),
        "offsets": offsets,
        "hsi_features": hsi_features[processed_indices],
        "labels": labels[processed_indices],
        "group_ids": group_ids[processed_indices],
        "mask_ids": mask_ids[processed_indices],
        "tile_indices": tile_indices[processed_indices],
        "tile_names": np.asarray(tile_names, dtype="U32"),
        "soft_labels": soft_labels[processed_indices],
        "class_values": class_values,
    }


def build_test(args, encoder, device):
    prior_data = np.load(args.prior_features)
    prior_tile_names = [
        str(value) for value in prior_data["tile_names"].tolist()
    ]
    prior_mask_ids = prior_data["mask_ids"].astype(np.int64)
    prior_tile_indices = prior_data["tile_indices"].astype(np.int64)
    prior_features = prior_data["features"].astype(np.float32)
    hsi_by_key = {
        (prior_tile_names[int(tile_index)], int(mask_id)): (
            prior_features[index, -144:].astype(np.float32)
        )
        for index, (mask_id, tile_index) in enumerate(
            zip(prior_mask_ids.tolist(), prior_tile_indices.tolist())
        )
    }
    segmentation_paths = sorted(
        Path(args.segmentation_dir).glob("*_segmentation.tif")
    )
    if args.max_tiles:
        segmentation_paths = segmentation_paths[: args.max_tiles]
    tile_names = [
        path.name[: -len("_segmentation.tif")]
        for path in segmentation_paths
    ]
    token_rows = []
    weight_rows = []
    index_rows = []
    mask_rows = []
    tile_index_rows = []
    hsi_rows = []
    for tile_index, (tile_name, segmentation_path) in enumerate(
        zip(tile_names, segmentation_paths)
    ):
        image, image_crs, image_transform, height, width = read_sam_rgb(
            Path(args.tile_dir) / f"{tile_name}.tif"
        )
        with rasterio.open(segmentation_path) as source:
            segmentation = source.read(1)
            if (
                source.crs != image_crs
                or source.height != height
                or source.width != width
                or source.transform != image_transform
            ):
                raise ValueError(f"{tile_name}: geographic mismatch")
        level_maps = encode_sam_levels(encoder, image)
        projections = get_projections(level_maps, device)
        projected_maps = project_level_maps(
            level_maps,
            projections,
            device,
        )
        mask_values = [
            int(value)
            for value in np.unique(segmentation)
            if value >= 0
        ]
        for mask_id in mask_values:
            mask = segmentation == mask_id
            tokens, weights, cell_indices = tokens_for_mask(
                projected_maps,
                mask,
            )
            token_rows.append(tokens)
            weight_rows.append(weights)
            index_rows.append(cell_indices)
            mask_rows.append(mask_id)
            tile_index_rows.append(tile_index)
            hsi_rows.append(hsi_by_key[(tile_name, mask_id)])
        print(f"{tile_name}: {len(mask_values)} masks")
        del level_maps, projected_maps, projections
        torch.cuda.empty_cache()

    offsets = np.zeros(len(mask_rows) + 1, dtype=np.int64)
    for index in range(len(mask_rows)):
        offsets[index + 1] = offsets[index] + len(token_rows[index])
    return {
        "tokens": np.concatenate(token_rows).astype(np.float16),
        "cell_weights": np.concatenate(weight_rows).astype(np.float32),
        "cell_indices": np.concatenate(index_rows).astype(np.int32),
        "offsets": offsets,
        "hsi_features": np.stack(hsi_rows).astype(np.float32),
        "mask_ids": np.asarray(mask_rows, dtype=np.int32),
        "tile_indices": np.asarray(tile_index_rows, dtype=np.int16),
        "tile_names": np.asarray(tile_names, dtype="U32"),
    }


def main():
    args = parse_args()
    if args.mode == "test":
        if args.segmentation_dir == r"workspace15_final\train_input":
            args.segmentation_dir = r"workspace13_train_test\test_input"
        if (
            args.out
            == r"workspace22_sam_querytokens\train_features\query_token_features.npz"
        ):
            args.out = (
                r"workspace22_sam_querytokens"
                r"\test_features\query_token_features.npz"
            )

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    sam = sam_model_registry["vit_h"](checkpoint=str(SAM_CHECKPOINT))
    encoder = sam.image_encoder.to(device).eval()
    if args.mode == "train":
        payload = build_train(args, encoder, device)
    else:
        payload = build_test(args, encoder, device)

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **payload)
    offsets = payload["offsets"]
    counts = np.diff(offsets)
    summary = {
        "mode": args.mode,
        "samples": int(len(offsets) - 1),
        "cells": int(len(payload["tokens"])),
        "tokens_per_mask": {
            "mean": float(counts.mean()),
            "median": float(np.median(counts)),
            "max": int(counts.max()),
        },
        "sam_levels": list(SAM_LEVELS),
        "projection_dim": PROJECTION_DIM,
        "projection_seed": PROJECTION_SEED,
        "max_mask_tokens": MAX_MASK_TOKENS,
        "hsi_dim": 144,
        "token_shape": [
            int(payload["tokens"].shape[0]),
            int(payload["tokens"].shape[1]),
            int(payload["tokens"].shape[2]),
        ],
        "output": str(output.resolve()),
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
