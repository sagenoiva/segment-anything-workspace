#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Render one original-vs-solid-farmland PNG for every classified tile."""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import rasterize


ARCGIS_SITE_PACKAGES = Path(
    r"D:\arcgis pro\bin\Python\envs\arcgispro-py3\Lib\site-packages"
)
if str(ARCGIS_SITE_PACKAGES) not in sys.path:
    sys.path.append(str(ARCGIS_SITE_PACKAGES))

import shapefile


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shp-dir", default=r"workspace8")
    parser.add_argument("--raster-dir", default=r"output\band4_10m")
    parser.add_argument("--out-dir", default=r"workspace8\png")
    parser.add_argument("--panel-size", type=int, default=620)
    return parser.parse_args()


def load_font(size, bold=False):
    names = ["seguisb.ttf", "segoeuib.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
    for name in names:
        path = Path(r"C:\Windows\Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def tile_position(path):
    match = re.search(r"tile_r(\d+)_c(\d+)", path.stem)
    if not match:
        raise ValueError(f"invalid tile name: {path.name}")
    return int(match.group(1)), int(match.group(2))


def load_global_stretch(tile_paths):
    values = []
    for tile_path in tile_paths:
        with rasterio.open(tile_path) as source:
            data = source.read([1, 2, 3])
        valid = data.max(axis=0) > 0
        values.append(data[:, valid].reshape(3, -1).astype(np.float32))
    combined = np.concatenate(values, axis=1)
    return np.percentile(combined, [2, 98], axis=1)


def stretch_rgb(data, limits):
    low = limits[0][:, None, None]
    high = limits[1][:, None, None]
    stretched = (data.astype(np.float32) - low) / np.maximum(high - low, 1e-6)
    return (np.clip(stretched, 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)


def rasterize_farmland(shp_path, shape, transform):
    reader = shapefile.Reader(str(shp_path), encoding="utf-8")
    geometries = [
        (item.shape.__geo_interface__, 1)
        for item in reader.iterShapeRecords()
        if int(item.record["is_farm"]) == 1
    ]
    if not geometries:
        return np.zeros(shape, dtype=bool)
    return rasterize(
        geometries,
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8,
    ).astype(bool)


def main():
    args = parse_args()
    shp_dir = Path(args.shp_dir)
    raster_dir = Path(args.raster_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shp_paths = sorted(shp_dir.glob("*.shp"), key=tile_position)
    if not shp_paths:
        raise FileNotFoundError(f"no shapefiles found in {shp_dir}")

    tile_paths = [
        raster_dir / f"{path.stem}.tif"
        for path in shp_paths
    ]
    stretch_limits = load_global_stretch(tile_paths)

    title_font = load_font(25, bold=True)
    label_font = load_font(21, bold=True)
    detail_font = load_font(16)
    farm_color = np.array([30, 210, 90], dtype=np.uint8)

    panel = args.panel_size
    header = 76
    footer = 52
    side_margin = 26
    gap = 30
    width = side_margin * 2 + panel * 2 + gap
    height = header + panel + footer

    for shp_path, tile_path in zip(shp_paths, tile_paths):
        with rasterio.open(tile_path) as source:
            data = source.read([1, 2, 3])
            transform = source.transform
            shape = data.shape[1:]

        rgb = stretch_rgb(data, stretch_limits)
        original = Image.fromarray(rgb).resize(
            (panel, panel),
            resample=Image.Resampling.LANCZOS,
        )

        mask = rasterize_farmland(shp_path, shape, transform)
        solid = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
        solid[mask] = farm_color
        farmland = Image.fromarray(solid).resize(
            (panel, panel),
            resample=Image.Resampling.NEAREST,
        )

        canvas = Image.new("RGB", (width, height), (18, 22, 25))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (side_margin, 18),
            f"{shp_path.stem} - farmland {mask.mean():.1%}",
            font=title_font,
            fill=(244, 247, 249),
        )

        left_x = side_margin
        right_x = side_margin + panel + gap
        image_y = header
        canvas.paste(original, (left_x, image_y))
        canvas.paste(farmland, (right_x, image_y))

        for x, label in [
            (left_x, "Original RGB"),
            (right_x, "Farmland only - solid fill"),
        ]:
            draw.rectangle(
                (x, image_y + 10, x + 230, image_y + 42),
                fill=(10, 12, 14),
            )
            draw.text(
                (x + 10, image_y + 14),
                label,
                font=label_font,
                fill=(245, 248, 250),
            )
            draw.rectangle(
                (x, image_y, x + panel - 1, image_y + panel - 1),
                outline=(92, 101, 108),
                width=2,
            )

        draw.text(
            (side_margin, height - 34),
            "Green = retained high-confidence agricultural land masks",
            font=detail_font,
            fill=(185, 195, 202),
        )

        output_path = out_dir / f"{shp_path.stem}.png"
        canvas.save(output_path)
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
