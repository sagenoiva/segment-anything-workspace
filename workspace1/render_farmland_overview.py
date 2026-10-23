#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Render a readable overview of classified farmland shapefiles."""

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
    parser.add_argument(
        "--raster-dir",
        default=r"output\band4_10m",
    )
    parser.add_argument(
        "--out",
        default=r"workspace8\farmland_overview.png",
    )
    parser.add_argument("--panel-size", type=int, default=320)
    parser.add_argument("--fill-alpha", type=float, default=0.22)
    parser.add_argument("--draw-outline", action="store_true")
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


def farmland_mask(shp_path, shape, transform):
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


def erode_binary(mask):
    result = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            result &= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    return result


def dilate_binary(mask):
    result = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            result |= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    return result


def main():
    args = parse_args()
    shp_dir = Path(args.shp_dir)
    raster_dir = Path(args.raster_dir)
    output_path = Path(args.out)

    shp_paths = sorted(shp_dir.glob("*.shp"), key=tile_position)
    if not shp_paths:
        raise FileNotFoundError(f"no shapefiles found in {shp_dir}")

    positions = {tile_position(path): path for path in shp_paths}
    rows = sorted({row for row, _ in positions})
    cols = sorted({col for _, col in positions})
    tile_paths = [
        raster_dir / f"{path.stem}.tif"
        for path in shp_paths
    ]
    stretch_limits = load_global_stretch(tile_paths)

    panel = args.panel_size
    margin_left = 105
    margin_top = 95
    margin_right = 30
    margin_bottom = 100
    width = margin_left + len(cols) * panel + margin_right
    height = margin_top + len(rows) * panel + margin_bottom
    canvas = Image.new("RGB", (width, height), (20, 24, 28))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(28, bold=True)
    label_font = load_font(16)
    small_font = load_font(13)

    draw.text(
        (margin_left, 24),
        (
            "Predicted farmland overview - solid overlay (p >= 0.99)"
            if args.fill_alpha >= 1.0
            else "Predicted farmland overview - high-confidence masks (p >= 0.99)"
        ),
        font=title_font,
        fill=(245, 248, 250),
    )

    for index, col in enumerate(cols):
        x = margin_left + index * panel + panel // 2
        draw.text(
            (x - 22, 70),
            f"c{col:03d}",
            font=label_font,
            fill=(210, 218, 224),
        )
    for index, row in enumerate(rows):
        y = margin_top + index * panel + panel // 2
        draw.text(
            (18, y - 10),
            f"r{row:03d}",
            font=label_font,
            fill=(210, 218, 224),
        )

    for row_index, row in enumerate(rows):
        for col_index, col in enumerate(cols):
            x = margin_left + col_index * panel
            y = margin_top + row_index * panel
            shp_path = positions.get((row, col))
            if shp_path is None:
                draw.rectangle(
                    (x, y, x + panel - 4, y + panel - 4),
                    fill=(38, 43, 48),
                    outline=(80, 88, 94),
                    width=2,
                )
                draw.text(
                    (x + panel // 2 - 28, y + panel // 2 - 8),
                    "not used",
                    font=small_font,
                    fill=(130, 140, 148),
                )
                continue

            tile_path = raster_dir / f"{shp_path.stem}.tif"
            with rasterio.open(tile_path) as source:
                data = source.read([1, 2, 3])
                transform = source.transform
                shape = data.shape[1:]
            rgb = stretch_rgb(data, stretch_limits)
            mask = farmland_mask(shp_path, shape, transform)

            rgb_image = Image.fromarray(rgb).resize(
                (panel - 4, panel - 4),
                resample=Image.Resampling.LANCZOS,
            )
            mask_image = Image.fromarray(mask.astype(np.uint8) * 255).resize(
                (panel - 4, panel - 4),
                resample=Image.Resampling.NEAREST,
            )
            base = np.asarray(rgb_image).copy()
            resized_mask = np.asarray(mask_image) > 0
            active = resized_mask
            green = np.array([50, 220, 85], dtype=np.float32)
            base[active] = (
                (1.0 - args.fill_alpha) * base[active].astype(np.float32)
                + args.fill_alpha * green
            ).astype(np.uint8)
            if args.draw_outline:
                edge = resized_mask & (~erode_binary(resized_mask))
                edge = dilate_binary(edge)
                base[edge] = np.array([35, 255, 75], dtype=np.uint8)
            canvas.paste(Image.fromarray(base), (x + 2, y + 2))
            draw.rectangle(
                (x, y, x + panel - 4, y + panel - 4),
                outline=(100, 110, 118),
                width=2,
            )
            draw.rectangle(
                (x + 8, y + 8, x + 8 + 244, y + 32),
                fill=(15, 18, 20),
            )
            draw.text(
                (x + 13, y + 11),
                f"{shp_path.stem} | farmland {mask.mean():.1%}",
                font=small_font,
                fill=(245, 248, 250),
            )

    legend_y = height - 62
    draw.rectangle(
        (margin_left, legend_y, margin_left + 26, legend_y + 20),
        fill=(50, 220, 85),
    )
    draw.text(
        (margin_left + 38, legend_y - 2),
        (
            "Predicted farmland - solid fill"
            if args.fill_alpha >= 1.0
            else "Predicted farmland fill + outline"
        ),
        font=label_font,
        fill=(235, 240, 243),
    )
    draw.text(
        (margin_left + 310, legend_y - 2),
        f"{len(shp_paths)} tiles | SHP retained in workspace8",
        font=label_font,
        fill=(190, 200, 207),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    print(f"Saved overview: {output_path}")
    print(f"Size: {canvas.width} x {canvas.height}")


if __name__ == "__main__":
    main()
