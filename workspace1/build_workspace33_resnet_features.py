#!/usr/bin/env python
"""Build multi-level ImageNet ResNet50 mask features."""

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
from torchvision.models import ResNet50_Weights, resnet50

from build_field2_sam_multilevel_features import read_sam_rgb


DEFAULT_ROOT = Path(r"workspace33_clean_12class")
RESNET_LEVELS = ("layer2", "layer3", "layer4")
PIXEL_MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    dtype=torch.float32,
).view(1, 3, 1, 1)
PIXEL_STD = torch.tensor(
    [0.229, 0.224, 0.225],
    dtype=torch.float32,
).view(1, 3, 1, 1)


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
        "--out-dir",
        default=str(DEFAULT_ROOT / "resnet_features"),
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def encode_resnet_levels(model, image, device):
    tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
    tensor = functional.interpolate(
        tensor.unsqueeze(0),
        size=(512, 512),
        mode="bilinear",
        align_corners=False,
    ).to(device)
    tensor = (
        tensor / 255.0 - PIXEL_MEAN.to(device)
    ) / PIXEL_STD.to(device)
    with torch.no_grad():
        features = model.conv1(tensor)
        features = model.bn1(features)
        features = model.relu(features)
        features = model.maxpool(features)
        features = model.layer1(features)
        layer2 = model.layer2(features)
        layer3 = model.layer3(layer2)
        layer4 = model.layer4(layer3)
    return {
        "layer2": layer2[0].float().cpu().numpy(),
        "layer3": layer3[0].float().cpu().numpy(),
        "layer4": layer4[0].float().cpu().numpy(),
    }


def pool_mask_feature(feature_map, mask):
    channels, height, width = feature_map.shape
    resized = functional.interpolate(
        torch.from_numpy(mask.astype(np.float32))[None, None],
        size=(height, width),
        mode="area",
    )[0, 0].numpy()
    rows, cols = np.nonzero(resized > 0)
    if len(rows) == 0:
        row, col = np.unravel_index(
            int(np.argmax(resized)),
            resized.shape,
        )
        rows = np.asarray([row])
        cols = np.asarray([col])
    weights = resized[rows, cols].astype(np.float32)
    weights /= max(float(weights.sum()), 1e-8)
    values = feature_map[:, rows, cols].T
    mean = np.sum(values * weights[:, None], axis=0)
    maximum = values.max(axis=0)
    return mean.astype(np.float32), maximum.astype(np.float32)


def main():
    args = parse_args()
    data = np.load(args.data)
    labels = data["labels"].astype(np.int16)
    group_ids = data["group_ids"].astype(np.int32)
    mask_ids = data["mask_ids"].astype(np.int32)
    tile_indices = data["tile_indices"].astype(np.int16)
    tile_names = [str(value) for value in data["tile_names"].tolist()]
    soft_labels = data["soft_labels"].astype(np.float32)
    class_values = data["class_values"].astype(np.int16)
    source_features = data["features"].astype(np.float32)
    hsi_features = source_features[:, -144:].astype(np.float32)
    indices_by_tile = {}
    for index, tile_index in enumerate(tile_indices.tolist()):
        indices_by_tile.setdefault(int(tile_index), []).append(index)

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    model = resnet50(weights=ResNet50_Weights.DEFAULT)
    model.eval().to(device)
    feature_rows = [None] * len(labels)
    level_dims = None
    for tile_index, indices in sorted(indices_by_tile.items()):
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
                raise ValueError(f"{tile_name}: CRS mismatch")
            if (source.height, source.width) != (height, width):
                raise ValueError(f"{tile_name}: shape mismatch")
            if source.transform != image_transform:
                raise ValueError(f"{tile_name}: transform mismatch")
        levels = encode_resnet_levels(model, image, device)
        if level_dims is None:
            level_dims = {
                name: [int(value.shape[0]), int(value.shape[1]), int(value.shape[2])]
                for name, value in levels.items()
            }
        for index in indices:
            mask = segmentation == int(mask_ids[index])
            if not mask.any():
                raise ValueError(
                    f"{tile_name}: missing mask {int(mask_ids[index])}"
                )
            vectors = []
            for name in RESNET_LEVELS:
                mean, maximum = pool_mask_feature(
                    levels[name],
                    mask,
                )
                vectors.extend([mean, maximum])
            feature_rows[index] = np.concatenate(vectors).astype(
                np.float32
            )
        print(
            f"{tile_name}: {len(indices)} masks",
            flush=True,
        )
        del image, levels
        torch.cuda.empty_cache()

    resnet_features = np.stack(feature_rows).astype(np.float32)
    combined = np.concatenate(
        [resnet_features, hsi_features],
        axis=1,
    ).astype(np.float32)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "labels": labels,
        "group_ids": group_ids,
        "mask_ids": mask_ids,
        "tile_indices": tile_indices,
        "tile_names": np.asarray(tile_names, dtype="U32"),
        "soft_labels": soft_labels,
        "class_values": class_values,
    }
    combined_path = out_dir / "resnet_hsi.npz"
    resnet_path = out_dir / "resnet_only.npz"
    np.savez_compressed(
        combined_path,
        features=combined,
        **common,
    )
    np.savez_compressed(
        resnet_path,
        features=resnet_features,
        **common,
    )
    summary = {
        "backbone": "resnet50",
        "weights": "ImageNet1K_V2",
        "levels": list(RESNET_LEVELS),
        "level_shapes": level_dims,
        "resnet_dim": int(resnet_features.shape[1]),
        "hsi_dim": int(hsi_features.shape[1]),
        "combined_dim": int(combined.shape[1]),
        "samples": int(len(labels)),
        "outputs": {
            "resnet_hsi": str(combined_path.resolve()),
            "resnet_only": str(resnet_path.resolve()),
        },
    }
    (out_dir / "features_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for path in (combined_path, resnet_path):
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "feature_dim": int(
                        np.load(path)["features"].shape[1]
                    ),
                    "samples": int(len(labels)),
                    "class_values": class_values.tolist(),
                    "class_counts": {
                        str(value): int((labels == value).sum())
                        for value in class_values.tolist()
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
