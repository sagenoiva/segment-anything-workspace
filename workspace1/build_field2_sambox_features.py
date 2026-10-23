#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract SAM box-prompt decoder and full-resolution mask features."""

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

from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAM_CHECKPOINT = PROJECT_ROOT / "sam_vit_h_4b8939.pth"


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
        default=r"workspace20_sambox\sambox_features.npz",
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


def decode_box_prompts(
    sam,
    image_embeddings,
    image_pe,
    boxes,
):
    sparse, dense = sam.prompt_encoder(
        points=None,
        boxes=boxes,
        masks=None,
    )
    output_tokens = torch.cat(
        [sam.mask_decoder.iou_token.weight, sam.mask_decoder.mask_tokens.weight],
        dim=0,
    )
    output_tokens = output_tokens.unsqueeze(0).expand(
        sparse.shape[0],
        -1,
        -1,
    )
    tokens = torch.cat([output_tokens, sparse], dim=1)
    src = torch.repeat_interleave(
        image_embeddings,
        tokens.shape[0],
        dim=0,
    )
    src = src + dense
    pos_src = torch.repeat_interleave(
        image_pe,
        tokens.shape[0],
        dim=0,
    )
    batch_size, channels, height, width = src.shape
    hidden, src = sam.mask_decoder.transformer(src, pos_src, tokens)
    iou_token_out = hidden[:, 0, :]
    mask_tokens_out = hidden[:, 1 : 1 + sam.mask_decoder.num_mask_tokens, :]
    src = src.transpose(1, 2).view(
        batch_size,
        channels,
        height,
        width,
    )
    upscaled = sam.mask_decoder.output_upscaling(src)
    hyper = torch.stack(
        [
            layer(mask_tokens_out[:, index, :])
            for index, layer in enumerate(
                sam.mask_decoder.output_hypernetworks_mlps
            )
        ],
        dim=1,
    )
    b, c, h, w = upscaled.shape
    low_res_masks = (
        hyper @ upscaled.view(b, c, h * w)
    ).view(b, -1, h, w)
    iou_predictions = sam.mask_decoder.iou_prediction_head(iou_token_out)
    return low_res_masks, iou_predictions, hyper, upscaled


def box_from_mask(mask):
    ys, xs = np.nonzero(mask)
    return np.asarray(
        [
            xs.min(),
            ys.min(),
            xs.max() + 1,
            ys.max() + 1,
        ],
        dtype=np.float32,
    )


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

    token_rows = [None] * len(labels)
    upscaled_mean_rows = [None] * len(labels)
    hsi_mean_rows = [None] * len(labels)
    hsi_std_rows = [None] * len(labels)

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
            hsi = warp_hyperspectral(
                hyperspectral,
                source_crs,
                bounds,
                crs,
                transform_geo,
                height,
                width,
            )
            hsi_valid = np.any(hsi != 0, axis=0)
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
                        iou_predictions,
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
                    decoded_masks = (
                        full_logits > sam.mask_threshold
                    ).cpu().numpy()
                    pooled_mean = []
                    for mask_index in range(len(batch_indices)):
                        mask = decoded_masks[mask_index]
                        if not mask.any():
                            mask = source_masks[mask_index]
                        mask_tensor = functional.interpolate(
                            torch.from_numpy(mask)
                            .float()[None, None]
                            .to(device),
                            size=(
                                upscaled.shape[-2],
                                upscaled.shape[-1],
                            ),
                            mode="nearest",
                        )[0, 0].bool()
                        if not mask_tensor.any():
                            ys, xs = np.nonzero(mask)
                            center_y = min(
                                upscaled.shape[-2] - 1,
                                int(round(float(ys.mean()) / 2.0)),
                            )
                            center_x = min(
                                upscaled.shape[-1] - 1,
                                int(round(float(xs.mean()) / 2.0)),
                            )
                            mask_tensor[center_y, center_x] = True
                        active = upscaled[
                            mask_index,
                            :,
                            mask_tensor,
                        ]
                        pooled_mean.append(
                            active.mean(dim=1).cpu().numpy()
                        )
                    del full_logits, upscaled

                for local_index, index in enumerate(batch_indices):
                    mask = decoded_masks[local_index]
                    if not mask.any():
                        mask = source_masks[local_index]
                    token_rows[index] = hyper[
                        local_index,
                        0,
                    ].cpu().numpy().astype(np.float32)
                    upscaled_mean_rows[index] = pooled_mean[
                        local_index
                    ]
                    hsi_mask = mask & hsi_valid
                    if hsi_mask.any():
                        hsi_values = hsi[:, hsi_mask].T
                        hsi_mean_rows[index] = hsi_values.mean(
                            axis=0
                        ).astype(np.float32)
                        hsi_std_rows[index] = hsi_values.std(
                            axis=0
                        ).astype(np.float32)
                    else:
                        hsi_mean_rows[index] = np.zeros(
                            72,
                            dtype=np.float32,
                        )
                        hsi_std_rows[index] = np.zeros(
                            72,
                            dtype=np.float32,
                        )
            print(
                f"{tile_name}: decoded {len(indices)} box prompts"
            )

    token_features = np.stack(token_rows).astype(np.float32)
    upscaled_mean = np.stack(upscaled_mean_rows).astype(np.float32)
    hsi_mean = np.stack(hsi_mean_rows).astype(np.float32)
    hsi_std = np.stack(hsi_std_rows).astype(np.float32)
    features = np.concatenate(
        [
            token_features,
            upscaled_mean,
            hsi_mean,
            hsi_std,
        ],
        axis=1,
    ).astype(np.float32)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        features=features,
        labels=labels,
        group_ids=group_ids,
        mask_ids=mask_ids,
        tile_indices=tile_indices,
        soft_labels=soft_labels,
        class_values=np.asarray(class_values, dtype=np.int16),
        token_features=token_features,
        upscaled_mean=upscaled_mean,
        hsi_mean=hsi_mean,
        hsi_std=hsi_std,
    )
    summary_out = {
        "samples": int(len(features)),
        "feature_dim": int(features.shape[1]),
        "token_dim": int(token_features.shape[1]),
        "upscaled_feature_dim": int(upscaled_mean.shape[1]),
        "hyperspectral_dim": 144,
        "class_values": class_values,
        "output": str(output.resolve()),
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
