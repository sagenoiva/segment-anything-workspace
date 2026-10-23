#!/usr/bin/env python
"""Build mask-local query-token features for the 12-class dataset."""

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

from build_field2_query_token_features import (
    get_projections,
    project_level_maps,
    tokens_for_mask,
)
from build_field2_sam_multilevel_features import (
    encode_sam_levels,
    read_sam_rgb,
)
from segment_anything import sam_model_registry


DEFAULT_ROOT = Path(r"workspace33_clean_12class")
SAM_CHECKPOINT = (
    Path(__file__).resolve().parents[1] / "sam_vit_h_4b8939.pth"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=str(DEFAULT_ROOT / "dataset" / "multilevel_features.npz"),
    )
    parser.add_argument("--tile-dir", default=r"output\band4_10m")
    parser.add_argument(
        "--segmentation-dir",
        default=r"output_mask\band4_10m",
    )
    parser.add_argument(
        "--out",
        default=str(
            DEFAULT_ROOT
            / "query_features"
            / "query_token_features.npz"
        ),
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    data = np.load(args.data)
    features = data["features"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    group_ids = data["group_ids"].astype(np.int64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    tile_names = [str(value) for value in data["tile_names"].tolist()]
    soft_labels = data["soft_labels"].astype(np.float32)
    class_values = data["class_values"].astype(np.int16)
    hsi_features = features[:, -144:].astype(np.float32)

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    sam = sam_model_registry["vit_h"](checkpoint=str(SAM_CHECKPOINT))
    encoder = sam.image_encoder.to(device).eval()

    indices_by_tile = {}
    for index, tile_index in enumerate(tile_indices.tolist()):
        indices_by_tile.setdefault(int(tile_index), []).append(index)

    token_rows_by_mask = [None] * len(labels)
    weight_rows_by_mask = [None] * len(labels)
    cell_rows_by_mask = [None] * len(labels)
    for tile_index, indices in sorted(indices_by_tile.items()):
        tile_name = tile_names[tile_index]
        image, image_crs, image_transform, height, width = read_sam_rgb(
            Path(args.tile_dir) / f"{tile_name}.tif"
        )
        segmentation_path = (
            Path(args.segmentation_dir)
            / f"{tile_name}_segmentation.tif"
        )
        with rasterio.open(segmentation_path) as source:
            segmentation = source.read(1)
            if source.crs != image_crs:
                raise ValueError(f"{tile_name}: CRS mismatch")
            if (source.height, source.width) != (height, width):
                raise ValueError(f"{tile_name}: shape mismatch")
            if source.transform != image_transform:
                raise ValueError(f"{tile_name}: transform mismatch")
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
            tokens, weights, cells = tokens_for_mask(
                projected_maps,
                mask,
            )
            token_rows_by_mask[index] = tokens
            weight_rows_by_mask[index] = weights
            cell_rows_by_mask[index] = cells
        print(
            f"{tile_name}: {len(indices)} masks",
            flush=True,
        )
        del image, level_maps, projections, projected_maps
        torch.cuda.empty_cache()

    offsets = np.zeros(len(labels) + 1, dtype=np.int64)
    for index in range(len(labels)):
        offsets[index + 1] = (
            offsets[index] + len(token_rows_by_mask[index])
        )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tokens": np.concatenate(token_rows_by_mask).astype(np.float16),
        "cell_weights": np.concatenate(weight_rows_by_mask).astype(
            np.float32
        ),
        "cell_indices": np.concatenate(cell_rows_by_mask).astype(
            np.int32
        ),
        "offsets": offsets,
        "hsi_features": hsi_features,
        "labels": labels,
        "group_ids": group_ids,
        "mask_ids": mask_ids,
        "tile_indices": tile_indices,
        "tile_names": np.asarray(tile_names, dtype="U32"),
        "soft_labels": soft_labels,
        "class_values": class_values,
    }
    np.savez_compressed(output, **payload)
    summary = {
        "samples": int(len(labels)),
        "tokens": int(len(payload["tokens"])),
        "layers": int(payload["tokens"].shape[1]),
        "token_dim": int(payload["tokens"].shape[2]),
        "hsi_dim": int(hsi_features.shape[1]),
        "class_values": class_values.tolist(),
        "output": str(output.resolve()),
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
