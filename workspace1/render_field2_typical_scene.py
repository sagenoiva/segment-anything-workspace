#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Render a typical HSI/label/SAM/prediction scene panel."""

import argparse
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds


CLASS_COLORS = {
    0: (245, 245, 245),
    1: (35, 132, 67),
    2: (247, 202, 72),
    3: (193, 105, 56),
    4: (229, 84, 75),
    5: (142, 68, 173),
    6: (52, 152, 219),
    7: (230, 126, 34),
    8: (127, 140, 141),
    9: (44, 62, 80),
    10: (39, 174, 96),
    11: (211, 84, 0),
    13: (41, 128, 185),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tile", default="tile_r007_c005")
    parser.add_argument(
        "--tile-dir",
        default=r"output\band4_10m",
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace23_all_labels_90_10\segmentation",
    )
    parser.add_argument(
        "--manual-dir",
        default=(
            r"workspace23_all_labels_90_10"
            r"\train_dataset\labeled_segmentation"
        ),
    )
    parser.add_argument(
        "--prediction-dir",
        default=(
            r"workspace23_all_labels_90_10"
            r"\thematic\prediction\prediction_maps"
        ),
    )
    parser.add_argument(
        "--hyperspectral",
        default=r"F:\桌面\数据\源数据\band72_38m.tif",
    )
    parser.add_argument("--hyperspectral-crs", default="EPSG:4547")
    parser.add_argument(
        "--bands",
        default="43,41,44",
    )
    parser.add_argument(
        "--out",
        default=(
            r"workspace23_all_labels_90_10"
            r"\typical_samples\tile_r007_c005_typical_scene.png"
        ),
    )
    return parser.parse_args()


def stretch_rgb(values):
    output = np.zeros_like(values, dtype=np.float32)
    for index in range(values.shape[0]):
        low, high = np.percentile(values[index], [2, 98])
        output[index] = (values[index] - low) / max(high - low, 1e-6)
    return np.clip(output, 0, 1).transpose(1, 2, 0)


def class_rgb(classes):
    image = np.full((*classes.shape, 3), 245, dtype=np.uint8)
    for value, color in CLASS_COLORS.items():
        image[classes == value] = color
    return image


def read_hsi_composite(
    path,
    source_crs,
    bounds,
    crs,
    transform,
    shape,
    bands,
):
    with rasterio.open(path) as source:
        transformed = transform_bounds(
            crs,
            source_crs,
            *bounds,
            densify_pts=21,
        )
        window = from_bounds(
            *transformed,
            transform=source.transform,
        ).round_offsets().round_lengths()
        data = source.read(
            bands,
            window=window,
        ).astype(np.float32)
        destination = np.zeros(
            (len(bands), shape[0], shape[1]),
            dtype=np.float32,
        )
        reproject(
            data,
            destination,
            src_transform=source.window_transform(window),
            src_crs=source_crs,
            src_nodata=0,
            dst_transform=transform,
            dst_crs=crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )
    return destination


def main():
    args = parse_args()
    tile_name = args.tile
    segmentation_path = (
        Path(args.segmentation_dir)
        / f"{tile_name}_segmentation.tif"
    )
    with rasterio.open(segmentation_path) as source:
        segmentation = source.read(1)
        transform = source.transform
        crs = source.crs
        bounds = tuple(source.bounds)
        shape = segmentation.shape
    with rasterio.open(
        Path(args.tile_dir) / f"{tile_name}.tif"
    ) as source:
        rgb = source.read([1, 2, 3]).astype(np.float32)
        rgb = stretch_rgb(rgb)
    manual = np.zeros(shape, dtype=np.int16)
    with rasterio.open(
        Path(args.manual_dir)
        / f"{tile_name}_labeled_classes.tif"
    ) as source:
        manual = source.read(1)
    prediction = np.zeros(shape, dtype=np.int16)
    with rasterio.open(
        Path(args.prediction_dir)
        / f"{tile_name}_predicted_classes.tif"
    ) as source:
        prediction = source.read(1)

    bands = [int(value) for value in args.bands.split(",")]
    source_crs = CRS.from_user_input(args.hyperspectral_crs)
    hsi = read_hsi_composite(
        args.hyperspectral,
        source_crs,
        bounds,
        crs,
        transform,
        shape,
        bands,
    )
    hsi_rgb = stretch_rgb(hsi)

    object_colors = np.random.RandomState(42).randint(
        30,
        240,
        (int(segmentation.max()) + 2, 3),
    ).astype(np.uint8)
    sam_rgb = rgb.copy()
    active = segmentation >= 0
    sam_rgb[active] = (
        rgb[active] * 0.30
        + object_colors[segmentation[active]] / 255.0 * 0.70
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 13))
    panels = [
        (hsi_rgb, f"40m HSI bands {args.bands}"),
        (class_rgb(manual) / 255.0, "10m manual class labels"),
        (np.clip(sam_rgb, 0, 1), "SAM object masks"),
        (class_rgb(prediction) / 255.0, "Model prediction"),
    ]
    for axis, (image, title) in zip(axes.flat, panels):
        axis.imshow(image)
        axis.set_title(title, fontsize=14)
        axis.axis("off")
    legend = [
        Patch(color=np.asarray(CLASS_COLORS[value]) / 255.0, label=str(value))
        for value in (1, 2, 3, 4, 6, 7, 8)
    ]
    axes[1, 1].legend(
        handles=legend,
        loc="lower right",
        fontsize=8,
        frameon=True,
        title="Class",
    )
    fig.suptitle(f"Typical scene: {tile_name}", fontsize=18)
    fig.tight_layout()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
