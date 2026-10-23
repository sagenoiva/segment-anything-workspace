#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract pointwise SAM box-decoder and hyperspectral features."""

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
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from build_field2_sambox_features import (
    SAM_CHECKPOINT,
    box_from_mask,
    decode_box_prompts,
)
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=r"workspace15_final\train_dataset\mask_features.npz",
    )
    parser.add_argument(
        "--soft-targets",
        default=r"workspace15_final\train_dataset\soft_targets.npz",
    )
    parser.add_argument(
        "--summary",
        default=r"workspace15_final\train_dataset\dataset_summary.json",
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace15_final\train_input",
    )
    parser.add_argument(
        "--sam-feature-dir",
        default=r"workspace15_final\train_input",
    )
    parser.add_argument(
        "--hyperspectral",
        default=r"F:\桌面\数据\源数据\band72_38m.tif",
    )
    parser.add_argument("--hyperspectral-crs", default="EPSG:4547")
    parser.add_argument(
        "--out",
        default=r"workspace20_sambox\sambox_point_features.npz",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def source_window_for_tile(source, tile_bounds, tile_crs, source_crs):
    transformed = transform_bounds(
        tile_crs,
        source_crs,
        *tile_bounds,
        densify_pts=21,
    )
    raw = from_bounds(
        *transformed,
        transform=source.transform,
    ).round_offsets().round_lengths()
    col_start = max(0, int(np.floor(raw.col_off)) - 2)
    row_start = max(0, int(np.floor(raw.row_off)) - 2)
    col_end = min(
        source.width,
        int(np.ceil(raw.col_off + raw.width)) + 2,
    )
    row_end = min(
        source.height,
        int(np.ceil(raw.row_off + raw.height)) + 2,
    )
    return Window(
        col_off=col_start,
        row_off=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )


def warp_hyperspectral(
    source,
    source_crs,
    bounds,
    crs,
    transform,
    height,
    width,
):
    window = source_window_for_tile(
        source,
        bounds,
        crs,
        source_crs,
    )
    data = source.read(window=window)
    destination = np.zeros((source.count, height, width), dtype=np.float32)
    reproject(
        source=data,
        destination=destination,
        src_transform=source.window_transform(window),
        src_crs=source_crs,
        src_nodata=0,
        dst_transform=transform,
        dst_crs=crs,
        dst_nodata=0,
        resampling=Resampling.bilinear,
        num_threads=2,
    )
    return destination


def main():
    args = parse_args()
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
    class_values = sorted(np.unique(labels).tolist())
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    source_classes = [
        int(value) for value in soft_data["class_values"].tolist()
    ]
    full_soft = soft_data["soft_labels"].astype(np.float32)
    soft_labels = np.zeros(
        (len(labels), len(class_values)),
        dtype=np.float32,
    )
    for source_index, class_value in enumerate(source_classes):
        if class_value in class_to_index:
            soft_labels[:, class_to_index[class_value]] += full_soft[
                :,
                source_index,
            ]
    soft_labels /= np.maximum(
        soft_labels.sum(axis=1, keepdims=True),
        1e-8,
    )

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    sam = sam_model_registry["vit_h"](checkpoint=str(SAM_CHECKPOINT))
    sam.prompt_encoder.to(device).eval()
    sam.mask_decoder.to(device).eval()
    transform = ResizeLongestSide(1024)
    image_pe = sam.prompt_encoder.get_dense_pe().to(device)
    source_crs = CRS.from_user_input(args.hyperspectral_crs)
    indices_by_tile = {}
    for index, tile_index in enumerate(tile_indices.tolist()):
        indices_by_tile.setdefault(int(tile_index), []).append(index)

    point_token = []
    point_map = []
    point_hsi = []
    point_soft = []
    point_weights = []
    point_mask_index = []
    decoded_cell_counts = np.zeros(len(labels), dtype=np.int32)

    with rasterio.open(args.hyperspectral) as hyperspectral:
        for tile_index, indices in sorted(indices_by_tile.items()):
            tile_name = tile_names[tile_index]
            with rasterio.open(
                Path(args.segmentation_dir)
                / f"{tile_name}_segmentation.tif"
            ) as source:
                segmentation = source.read(1)
                transform_geo = source.transform
                crs = source.crs
                bounds = tuple(source.bounds)
                height = source.height
                width = source.width
            feature_map = np.load(
                Path(args.sam_feature_dir)
                / f"{tile_name}_features.npy"
            )[0].astype(np.float32)
            image_embedding = torch.from_numpy(
                feature_map[None]
            ).to(device)
            hsi_512 = warp_hyperspectral(
                hyperspectral,
                source_crs,
                bounds,
                crs,
                transform_geo,
                height,
                width,
            )
            hsi_64 = hsi_512.reshape(
                72,
                64,
                8,
                64,
                8,
            ).mean(axis=(2, 4))
            for start in range(0, len(indices), args.batch_size):
                batch_indices = indices[start : start + args.batch_size]
                source_masks = [
                    segmentation == int(mask_ids[index])
                    for index in batch_indices
                ]
                boxes = np.stack(
                    [box_from_mask(mask) for mask in source_masks]
                )
                transformed_boxes = torch.from_numpy(
                    transform.apply_boxes(
                        boxes,
                        (height, width),
                    ).astype(np.float32)
                ).to(device)
                with torch.no_grad():
                    (
                        low_res_masks,
                        _,
                        hyper,
                        upscaled,
                    ) = decode_box_prompts(
                        sam,
                        image_embedding,
                        image_pe,
                        transformed_boxes,
                    )
                    full_logits = sam.postprocess_masks(
                        low_res_masks[:, 0:1],
                        (1024, 1024),
                        (height, width),
                    )[:, 0]
                    masks_512 = (
                        full_logits > sam.mask_threshold
                    ).cpu().numpy()
                    map_64 = functional.adaptive_avg_pool2d(
                        upscaled,
                        (64, 64),
                    ).cpu().numpy()

                for local_index, index in enumerate(batch_indices):
                    mask_512 = masks_512[local_index]
                    if not mask_512.any():
                        mask_512 = source_masks[local_index]
                    mask_64 = functional.interpolate(
                        torch.from_numpy(mask_512)
                        .float()[None, None],
                        size=(64, 64),
                        mode="nearest",
                    )[0, 0].numpy() > 0
                    ys, xs = np.nonzero(mask_64)
                    if len(ys) == 0:
                        ys = np.asarray([32])
                        xs = np.asarray([32])
                    count = len(ys)
                    decoded_cell_counts[index] = count
                    token_vector = hyper[
                        local_index,
                        0,
                    ].cpu().numpy().astype(np.float32)
                    point_token.append(
                        np.repeat(token_vector[None], count, axis=0)
                    )
                    point_map.append(
                        map_64[local_index][:, ys, xs].T.astype(
                            np.float32
                        )
                    )
                    point_hsi.append(
                        hsi_64[:, ys, xs].T.astype(np.float32)
                    )
                    point_soft.append(
                        np.repeat(
                            soft_labels[index][None],
                            count,
                            axis=0,
                        )
                    )
                    point_weights.append(
                        np.full(
                            count,
                            1.0 / count,
                            dtype=np.float32,
                        )
                    )
                    point_mask_index.append(
                        np.full(count, index, dtype=np.int32)
                    )
            print(f"{tile_name}: prepared {len(indices)} masks")

    point_token = np.concatenate(point_token).astype(np.float32)
    point_map = np.concatenate(point_map).astype(np.float32)
    point_hsi = np.concatenate(point_hsi).astype(np.float32)
    point_soft = np.concatenate(point_soft).astype(np.float32)
    point_weights = np.concatenate(point_weights).astype(np.float32)
    point_mask_index = np.concatenate(point_mask_index).astype(np.int32)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        point_token=point_token,
        point_map=point_map,
        point_hsi=point_hsi,
        point_soft_labels=point_soft,
        point_weights=point_weights,
        point_mask_index=point_mask_index,
        labels=labels,
        group_ids=group_ids,
        mask_ids=mask_ids,
        tile_indices=tile_indices,
        soft_labels=soft_labels,
        decoded_cell_counts=decoded_cell_counts,
        class_values=np.asarray(class_values, dtype=np.int16),
    )
    summary_out = {
        "masks": int(len(labels)),
        "points": int(len(point_token)),
        "token_dim": 32,
        "feature_map_dim": 32,
        "hyperspectral_dim": 72,
        "class_values": class_values,
        "mean_cells_per_mask": float(decoded_cell_counts.mean()),
        "min_cells_per_mask": int(decoded_cell_counts.min()),
        "max_cells_per_mask": int(decoded_cell_counts.max()),
        "output": str(output.resolve()),
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
