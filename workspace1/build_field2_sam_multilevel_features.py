#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract mask-pooled features from multiple depths of the SAM encoder."""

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
from rasterio.crs import CRS

from build_field2_unlabeled_mask_features import (
    warp_hyperspectral_to_tile,
)
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAM_CHECKPOINT = PROJECT_ROOT / "sam_vit_h_4b8939.pth"
SAM_LEVELS = (
    "patch",
    "block01",
    "block08",
    "block16",
    "block24",
    "block32",
    "neck",
)
CAPTURE_BLOCKS = {1, 8, 16, 24, 32}
GRID_SIZE = 64
PIXEL_MEAN = torch.tensor(
    [123.675, 116.28, 103.53],
    dtype=torch.float32,
).view(1, 3, 1, 1)
PIXEL_STD = torch.tensor(
    [58.395, 57.12, 57.375],
    dtype=torch.float32,
).view(1, 3, 1, 1)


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
        "--hyperspectral",
        default=r"F:\桌面\数据\源数据\band72_38m.tif",
    )
    parser.add_argument("--hyperspectral-crs", default="EPSG:4547")
    parser.add_argument(
        "--out",
        default=(
            r"workspace21_sam_multilevel"
            r"\train_features\multilevel_features.npz"
        ),
    )
    parser.add_argument(
        "--max-tiles",
        type=int,
        default=0,
        help="Debug-only tile limit; 0 processes all tiles.",
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def read_sam_rgb(tile_path):
    """Match the min/max 8-bit conversion used by the AMG pipeline."""
    with rasterio.open(tile_path) as source:
        if source.count < 3:
            raise ValueError(f"{tile_path}: expected at least 3 bands")
        data = source.read([1, 2, 3]).transpose(1, 2, 0)
        crs = source.crs
        transform = source.transform
        height = source.height
        width = source.width
    if data.dtype != np.uint8:
        values = data.astype(np.float64)
        low = values.min()
        high = values.max()
        if high > low:
            values = (values - low) / (high - low + 1e-8) * 255.0
        data = values.astype(np.uint8)
    return data, crs, transform, height, width


def encode_sam_levels(encoder, image):
    tensor = ResizeLongestSide(1024).apply_image(image)
    tensor = torch.as_tensor(
        tensor,
        device=next(encoder.parameters()).device,
    )
    tensor = tensor.permute(2, 0, 1).contiguous()[None]
    with torch.no_grad():
        tensor = (
            tensor.float()
            - PIXEL_MEAN.to(tensor.device)
        ) / PIXEL_STD.to(tensor.device)
        height, width = tensor.shape[-2:]
        tensor = functional.pad(
            tensor,
            (
                0,
                encoder.img_size - width,
                0,
                encoder.img_size - height,
            ),
        )
        features = encoder.patch_embed(tensor)
        if encoder.pos_embed is not None:
            features = features + encoder.pos_embed
        outputs = {"patch": features}
        for index, block in enumerate(encoder.blocks, start=1):
            features = block(features)
            if index in CAPTURE_BLOCKS:
                outputs[f"block{index:02d}"] = features
        neck = encoder.neck(features.permute(0, 3, 1, 2))
        outputs["neck"] = neck

    cpu_outputs = {}
    for name in SAM_LEVELS:
        value = outputs[name].detach()
        if value.shape[1] != GRID_SIZE:
            value = value.permute(0, 2, 3, 1)
        cpu_outputs[name] = (
            value[0].float().cpu().numpy().astype(np.float32)
        )
    return cpu_outputs


def mask_to_grid(mask):
    height, width = mask.shape
    scale = 1024.0 / max(height, width)
    resized_h = max(1, int(round(height * scale)))
    resized_w = max(1, int(round(width * scale)))
    feature_h = min(
        GRID_SIZE,
        max(1, int(np.ceil(resized_h / 16.0))),
    )
    feature_w = min(
        GRID_SIZE,
        max(1, int(np.ceil(resized_w / 16.0))),
    )
    resized_mask = functional.interpolate(
        torch.from_numpy(mask.astype(np.float32))[None, None],
        size=(feature_h, feature_w),
        mode="area",
    )[0, 0].numpy()
    coverage = np.zeros(
        (GRID_SIZE, GRID_SIZE),
        dtype=np.float32,
    )
    coverage[:feature_h, :feature_w] = resized_mask
    rows, cols = np.nonzero(coverage > 0)
    if len(rows) == 0:
        row, col = np.unravel_index(
            int(np.argmax(coverage)),
            coverage.shape,
        )
        rows = np.asarray([row])
        cols = np.asarray([col])
    weights = coverage[rows, cols].astype(np.float32)
    weights /= max(float(weights.sum()), 1e-8)
    return rows, cols, weights


def pool_feature_map(feature_map, grid_info):
    rows, cols, weights = grid_info
    values = feature_map[rows, cols]
    mean = np.sum(values * weights[:, None], axis=0)
    maximum = values.max(axis=0)
    return mean.astype(np.float32), maximum.astype(np.float32)


def make_mask_record(level_maps, mask, hsi_tile, hsi_valid):
    grid_info = mask_to_grid(mask)
    source_vectors = []
    for level_name in SAM_LEVELS:
        mean, maximum = pool_feature_map(
            level_maps[level_name],
            grid_info,
        )
        source_vectors.extend([mean, maximum])
    hsi_mask = mask & hsi_valid
    if not hsi_mask.any():
        hsi_mask = mask
    hsi_values = hsi_tile[:, hsi_mask].T.astype(np.float32)
    source_vectors.extend(
        [
            hsi_values.mean(axis=0).astype(np.float32),
            hsi_values.std(axis=0).astype(np.float32),
        ]
    )
    return np.concatenate(source_vectors).astype(np.float32)


def level_dimensions(level_maps):
    dims = {}
    for level_name in SAM_LEVELS:
        dims[f"{level_name}_mean"] = int(
            level_maps[level_name].shape[-1]
        )
        dims[f"{level_name}_max"] = int(
            level_maps[level_name].shape[-1]
        )
    dims["hsi_mean"] = 72
    dims["hsi_std"] = 72
    return dims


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
    class_values = [int(value) for value in soft_data["class_values"]]
    soft_labels = soft_data["soft_labels"].astype(np.float32)

    indices_by_tile = {}
    for index, tile_index in enumerate(tile_indices.tolist()):
        indices_by_tile.setdefault(int(tile_index), []).append(index)

    records = [None] * len(labels)
    level_dims = None
    tile_items = sorted(indices_by_tile.items())
    if args.max_tiles:
        tile_items = tile_items[: args.max_tiles]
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
            if source.crs != image_crs:
                raise ValueError(f"{tile_name}: RGB/segmentation CRS mismatch")
            if source.height != height or source.width != width:
                raise ValueError(f"{tile_name}: RGB/segmentation shape mismatch")
            if source.transform != image_transform:
                raise ValueError(
                    f"{tile_name}: RGB/segmentation transform mismatch"
                )
        level_maps = encode_sam_levels(encoder, image)
        level_dims = level_dimensions(level_maps)
        for index in indices:
            mask = segmentation == int(mask_ids[index])
            if not mask.any():
                raise ValueError(
                    f"{tile_name}: missing mask {int(mask_ids[index])}"
                )
            sam_record = make_mask_record(
                level_maps,
                mask,
                np.zeros((72, height, width), dtype=np.float32),
                np.ones((height, width), dtype=bool),
            )
            records[index] = np.concatenate(
                [sam_record[:-144], hsi_features[index]]
            ).astype(np.float32)
        print(
            f"{tile_name}: {len(indices)} masks, "
            f"feature_dim={records[indices[0]].shape[0]}"
        )
        del level_maps
        torch.cuda.empty_cache()
    return {
        "features": np.stack(records).astype(np.float32),
        "labels": labels,
        "group_ids": group_ids,
        "mask_ids": mask_ids,
        "tile_indices": tile_indices,
        "tile_names": np.asarray(tile_names, dtype="U32"),
        "soft_labels": soft_labels,
        "class_values": np.asarray(class_values, dtype=np.int16),
        "level_dims": level_dims,
        "mode": "train",
    }


def build_test(args, encoder, device):
    segmentation_paths = sorted(
        Path(args.segmentation_dir).glob("*_segmentation.tif")
    )
    if args.max_tiles:
        segmentation_paths = segmentation_paths[: args.max_tiles]
    if not segmentation_paths:
        raise ValueError("no test segmentation files found")
    tile_names = [
        path.name[: -len("_segmentation.tif")]
        for path in segmentation_paths
    ]
    source_crs = CRS.from_user_input(args.hyperspectral_crs)
    records = []
    mask_id_rows = []
    tile_index_rows = []
    level_dims = None
    with rasterio.open(args.hyperspectral) as hyperspectral:
        for tile_index, (tile_name, segmentation_path) in enumerate(
            zip(tile_names, segmentation_paths)
        ):
            image, image_crs, image_transform, height, width = read_sam_rgb(
                Path(args.tile_dir) / f"{tile_name}.tif"
            )
            with rasterio.open(segmentation_path) as source:
                segmentation = source.read(1)
                if source.crs != image_crs:
                    raise ValueError(f"{tile_name}: CRS mismatch")
                if (source.height, source.width) != (height, width):
                    raise ValueError(f"{tile_name}: shape mismatch")
                bounds = tuple(source.bounds)
            hsi_tile = warp_hyperspectral_to_tile(
                hyperspectral,
                source_crs,
                bounds,
                image_crs,
                image_transform,
                height,
                width,
                "bilinear",
            )
            hsi_valid = np.any(hsi_tile != 0, axis=0)
            level_maps = encode_sam_levels(encoder, image)
            level_dims = level_dimensions(level_maps)
            mask_values = [
                int(value)
                for value in np.unique(segmentation)
                if value >= 0
            ]
            for mask_id in mask_values:
                mask = segmentation == mask_id
                records.append(
                    make_mask_record(
                        level_maps,
                        mask,
                        hsi_tile,
                        hsi_valid,
                    )
                )
                mask_id_rows.append(mask_id)
                tile_index_rows.append(tile_index)
            print(f"{tile_name}: {len(mask_values)} masks")
            del hsi_tile, hsi_valid, level_maps
            torch.cuda.empty_cache()
    return {
        "features": np.stack(records).astype(np.float32),
        "mask_ids": np.asarray(mask_id_rows, dtype=np.int32),
        "tile_indices": np.asarray(tile_index_rows, dtype=np.int16),
        "tile_names": np.asarray(tile_names, dtype="U32"),
        "level_dims": level_dims,
        "mode": "test",
    }


def main():
    args = parse_args()
    if args.mode == "test":
        defaults = {
            "segmentation_dir": r"workspace13_train_test\test_input",
            "out": (
                r"workspace21_sam_multilevel"
                r"\test_features\multilevel_features.npz"
            ),
        }
        if args.segmentation_dir == r"workspace15_final\train_input":
            args.segmentation_dir = defaults["segmentation_dir"]
        if (
            args.out
            == r"workspace21_sam_multilevel\train_features\multilevel_features.npz"
        ):
            args.out = defaults["out"]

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
    metadata = {
        "mode": payload.pop("mode"),
        "level_dims": payload.pop("level_dims"),
    }
    np.savez_compressed(output, **payload)
    summary = {
        "mode": args.mode,
        "samples": int(payload["features"].shape[0]),
        "feature_dim": int(payload["features"].shape[1]),
        "sam_levels": list(SAM_LEVELS),
        "captured_blocks": sorted(CAPTURE_BLOCKS),
        "pooling": "mask-weighted mean + max",
        "level_dims": metadata["level_dims"],
        "output": str(output.resolve()),
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
