#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build pointwise SAM box-prompt features for all unlabeled test masks."""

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

from build_field2_sambox_features import (
    SAM_CHECKPOINT,
    box_from_mask,
    decode_box_prompts,
)
from build_field2_sambox_point_features import (
    source_window_for_tile,
    warp_hyperspectral,
)
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace13_train_test\test_input",
    )
    parser.add_argument(
        "--sam-feature-dir",
        default=r"workspace13_train_test\test_input",
    )
    parser.add_argument(
        "--hyperspectral",
        default=r"F:\桌面\数据\源数据\band72_38m.tif",
    )
    parser.add_argument("--hyperspectral-crs", default="EPSG:4547")
    parser.add_argument(
        "--out",
        default=r"workspace20_sambox\test_point_features.npz",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    segmentation_dir = Path(args.segmentation_dir)
    sam_feature_dir = Path(args.sam_feature_dir)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    sam = sam_model_registry["vit_h"](checkpoint=str(SAM_CHECKPOINT))
    sam.prompt_encoder.to(device).eval()
    sam.mask_decoder.to(device).eval()
    image_pe = sam.prompt_encoder.get_dense_pe().to(device)
    resize_transform = ResizeLongestSide(1024)
    source_crs = CRS.from_user_input(args.hyperspectral_crs)

    point_token = []
    point_map = []
    point_hsi = []
    point_weights = []
    point_mask_index = []
    mask_ids_all = []
    tile_names_all = []
    mask_areas = []
    decoded_cell_counts = []
    tile_indices_all = []
    tile_summaries = {}

    with rasterio.open(args.hyperspectral) as hyperspectral:
        segmentation_paths = sorted(
            segmentation_dir.glob("*_segmentation.tif")
        )
        for tile_index, segmentation_path in enumerate(segmentation_paths):
            tile_name = segmentation_path.name[
                : -len("_segmentation.tif")
            ]
            with rasterio.open(segmentation_path) as source:
                segmentation = source.read(1)
                image_transform = source.transform
                crs = source.crs
                bounds = tuple(source.bounds)
                height = source.height
                width = source.width
            feature_map = np.load(
                sam_feature_dir / f"{tile_name}_features.npy"
            )[0].astype(np.float32)
            image_embedding = torch.from_numpy(
                feature_map[None]
            ).to(device)
            hsi_512 = warp_hyperspectral(
                hyperspectral,
                source_crs,
                bounds,
                crs,
                image_transform,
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
            mask_id_values = [
                int(value)
                for value in np.unique(segmentation)
                if value >= 0
            ]
            for start in range(0, len(mask_id_values), args.batch_size):
                batch_mask_ids = mask_id_values[
                    start : start + args.batch_size
                ]
                source_masks = [
                    segmentation == mask_id
                    for mask_id in batch_mask_ids
                ]
                boxes = np.stack(
                    [box_from_mask(mask) for mask in source_masks]
                )
                transformed_boxes = torch.from_numpy(
                    resize_transform.apply_boxes(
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
                for local_index, mask_id in enumerate(batch_mask_ids):
                    global_mask_index = len(mask_ids_all)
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
                    point_token.append(
                        np.repeat(
                            hyper[local_index, 0]
                            .cpu()
                            .numpy()[None],
                            count,
                            axis=0,
                        ).astype(np.float32)
                    )
                    point_map.append(
                        map_64[local_index][:, ys, xs].T.astype(
                            np.float32
                        )
                    )
                    point_hsi.append(
                        hsi_64[:, ys, xs].T.astype(np.float32)
                    )
                    point_weights.append(
                        np.full(
                            count,
                            1.0 / count,
                            dtype=np.float32,
                        )
                    )
                    point_mask_index.append(
                        np.full(
                            count,
                            global_mask_index,
                            dtype=np.int32,
                        )
                    )
                    mask_ids_all.append(mask_id)
                    tile_names_all.append(tile_name)
                    tile_indices_all.append(tile_index)
                    mask_areas.append(int(mask_512.sum()))
                    decoded_cell_counts.append(count)
            tile_summaries[tile_name] = len(mask_id_values)
            print(f"{tile_name}: prepared {len(mask_id_values)} masks")

    point_token = np.concatenate(point_token).astype(np.float32)
    point_map = np.concatenate(point_map).astype(np.float32)
    point_hsi = np.concatenate(point_hsi).astype(np.float32)
    point_weights = np.concatenate(point_weights).astype(np.float32)
    point_mask_index = np.concatenate(point_mask_index).astype(np.int32)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        point_token=point_token,
        point_map=point_map,
        point_hsi=point_hsi,
        point_weights=point_weights,
        point_mask_index=point_mask_index,
        mask_ids=np.asarray(mask_ids_all, dtype=np.int32),
        tile_indices=np.asarray(tile_indices_all, dtype=np.int16),
        tile_names=np.asarray(tile_names_all, dtype="U32"),
        mask_areas=np.asarray(mask_areas, dtype=np.int32),
        decoded_cell_counts=np.asarray(
            decoded_cell_counts,
            dtype=np.int32,
        ),
    )
    summary = {
        "tiles": [path.stem[:-len("_segmentation")]
                  for path in segmentation_paths],
        "tile_summaries": tile_summaries,
        "masks": len(mask_ids_all),
        "points": len(point_token),
        "token_dim": 32,
        "feature_map_dim": 32,
        "hyperspectral_dim": 72,
        "mean_cells_per_mask": float(
            np.mean(decoded_cell_counts)
        ),
        "output": str(output.resolve()),
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
