#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Create a contact sheet from fused farmland PNGs."""

import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--thumb-width", type=int, default=320)
    return parser.parse_args()


def tile_position(path):
    match = re.search(r"tile_r(\d+)_c(\d+)", path.stem)
    return int(match.group(1)), int(match.group(2)) if match else (0, 0)


def load_font(size, bold=False):
    names = ["seguisb.ttf", "segoeuib.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
    for name in names:
        path = Path(r"C:\Windows\Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def main():
    args = parse_args()
    image_paths = sorted(
        Path(args.image_dir).glob("*_fused.png"),
        key=tile_position,
    )
    if not image_paths:
        raise FileNotFoundError("no fused PNG files found")

    columns = args.columns
    rows = (len(image_paths) + columns - 1) // columns
    thumb_width = args.thumb_width
    sample = Image.open(image_paths[0])
    thumb_height = round(sample.height * thumb_width / sample.width)
    gap = 14
    margin = 24
    title_height = 62
    width = margin * 2 + columns * thumb_width + (columns - 1) * gap
    height = title_height + margin + rows * thumb_height + (rows - 1) * gap + margin
    canvas = Image.new("RGB", (width, height), (18, 22, 25))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(26, bold=True)
    draw.text(
        (margin, 18),
        "80/20 AMG model - unannotated tiles inference",
        font=title_font,
        fill=(245, 248, 250),
    )

    for index, image_path in enumerate(image_paths):
        row, col = divmod(index, columns)
        x = margin + col * (thumb_width + gap)
        y = title_height + row * (thumb_height + gap)
        image = Image.open(image_path).resize(
            (thumb_width, thumb_height),
            resample=Image.Resampling.LANCZOS,
        )
        canvas.paste(image, (x, y))
        draw.rectangle(
            (x, y, x + thumb_width - 1, y + thumb_height - 1),
            outline=(90, 99, 106),
            width=2,
        )

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    print(f"Saved: {output_path}")
    print(f"Images: {len(image_paths)}")
    print(f"Size: {canvas.width} x {canvas.height}")


if __name__ == "__main__":
    main()
