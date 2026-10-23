#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Create four regional thematic maps from the combined mosaic."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import rasterio
from rasterio.windows import from_bounds

from render_field2_prediction_mosaic import (
    class_color_image,
    load_font,
    overlay_image,
    stretch_rgb,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--annotations",
        default=(
            r"workspace23_all_labels_90_10"
            r"\annotations\field2_all.geojson"
        ),
    )
    parser.add_argument(
        "--thematic-dir",
        default=r"workspace23_all_labels_90_10\thematic",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace23_all_labels_90_10\regions",
    )
    parser.add_argument("--buffer-metres", type=float, default=600.0)
    return parser.parse_args()


def geometry_bounds(geometry):
    xs = []
    ys = []

    def visit(value):
        if isinstance(value, (list, tuple)):
            if len(value) == 2 and all(
                isinstance(item, (int, float)) for item in value
            ):
                xs.append(float(value[0]))
                ys.append(float(value[1]))
            else:
                for item in value:
                    visit(item)

    visit(geometry.get("coordinates", []))
    return min(xs), min(ys), max(xs), max(ys)


def crop_dataset(path, bounds):
    with rasterio.open(path) as source:
        left = max(source.bounds.left, bounds[0])
        bottom = max(source.bounds.bottom, bounds[1])
        right = min(source.bounds.right, bounds[2])
        top = min(source.bounds.top, bounds[3])
        if left >= right or bottom >= top:
            raise ValueError(f"empty crop for {path}")
        window = from_bounds(
            left,
            bottom,
            right,
            top,
            transform=source.transform,
        ).round_offsets().round_lengths()
        data = source.read(window=window)
        transform = source.window_transform(window)
        profile = source.profile.copy()
        profile.update(transform=transform)
        return data, profile


def write_raster(path, data, profile):
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(data)


def add_label(image, text, font):
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (0, 0, image.width, 54),
        fill=(247, 248, 249),
    )
    draw.text((16, 10), text, font=font, fill=(25, 31, 36))
    return image


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(
        Path(args.annotations).read_text(encoding="utf-8")
    )
    source_bounds = {}
    for feature in payload["features"]:
        source = str(feature["properties"]["source"])
        bounds = geometry_bounds(feature["geometry"])
        if source not in source_bounds:
            source_bounds[source] = list(bounds)
        else:
            current = source_bounds[source]
            current[0] = min(current[0], bounds[0])
            current[1] = min(current[1], bounds[1])
            current[2] = max(current[2], bounds[2])
            current[3] = max(current[3], bounds[3])

    thematic_dir = Path(args.thematic_dir)
    original_path = (
        thematic_dir / "visualization" / "original_mosaic.tif"
    )
    manual_path = thematic_dir / "manual_class_mosaic.tif"
    thematic_path = thematic_dir / "thematic_manual_plus_prediction.tif"
    font = load_font(24, bold=True)
    small_font = load_font(22, bold=True)
    summary = {}
    contact_images = []
    source_order = ["field2p1", "field2p2", "field2p3", "field2p4"]
    for source in source_order:
        bounds = source_bounds[source]
        bounds = (
            bounds[0] - args.buffer_metres,
            bounds[1] - args.buffer_metres,
            bounds[2] + args.buffer_metres,
            bounds[3] + args.buffer_metres,
        )
        rgb_data, rgb_profile = crop_dataset(
            original_path,
            bounds,
        )
        manual_data, manual_profile = crop_dataset(
            manual_path,
            bounds,
        )
        thematic_data, thematic_profile = crop_dataset(
            thematic_path,
            bounds,
        )
        prediction_data, prediction_profile = crop_dataset(
            thematic_dir / "prediction_all_masks.tif",
            bounds,
        )
        if not (
            manual_data.shape[1:] == thematic_data.shape[1:]
            and prediction_data.shape[1:] == thematic_data.shape[1:]
        ):
            raise ValueError(f"{source}: crop shape mismatch")
        write_raster(
            out_dir / f"{source}_manual.tif",
            manual_data,
            manual_profile,
        )
        write_raster(
            out_dir / f"{source}_prediction.tif",
            prediction_data,
            prediction_profile,
        )
        write_raster(
            out_dir / f"{source}_thematic.tif",
            thematic_data,
            thematic_profile,
        )
        rgb = stretch_rgb(rgb_data[:3])
        manual_rgb = class_color_image(manual_data[0])
        thematic_rgb = class_color_image(thematic_data[0])
        overlay_rgb = overlay_image(rgb, thematic_data[0], 0.60)
        panels = [
            (rgb, "原图像"),
            (manual_rgb, "人工类别"),
            (thematic_rgb, "人工+预测专题图"),
            (overlay_rgb, "60%叠加"),
        ]
        panel_width = 620
        panel_height = int(
            panel_width * rgb.shape[0] / rgb.shape[1]
        )
        margin = 20
        header = 58
        gap = 14
        canvas = Image.new(
            "RGB",
            (
                margin * 2 + panel_width * 4 + gap * 3,
                header + panel_height + margin,
            ),
            (247, 248, 249),
        )
        for index, (values, title) in enumerate(panels):
            x = margin + index * (panel_width + gap)
            image = Image.fromarray(values).resize(
                (panel_width, panel_height),
                Image.Resampling.LANCZOS,
            )
            image = add_label(image, title, font)
            canvas.paste(image, (x, 0))
        canvas.save(out_dir / f"{source}_comparison.png")

        contact = ImageOps.contain(
            Image.fromarray(thematic_rgb),
            (900, 620),
            Image.Resampling.LANCZOS,
        )
        cell = Image.new("RGB", (920, 670), (247, 248, 249))
        cell.paste(
            contact,
            (
                (cell.width - contact.width) // 2,
                48 + (620 - contact.height) // 2,
            ),
        )
        cell = add_label(cell, source, small_font)
        contact_images.append(cell)
        summary[source] = {
            "shape": list(thematic_data.shape),
            "manual_pixels": int((manual_data[0] > 0).sum()),
            "prediction_pixels": int((prediction_data[0] > 0).sum()),
            "thematic": f"{source}_thematic.tif",
            "comparison": f"{source}_comparison.png",
        }
        print(
            f"{source}: shape={thematic_data.shape}, "
            f"manual={summary[source]['manual_pixels']}"
        )

    width = max(image.width for image in contact_images)
    height = max(image.height for image in contact_images)
    sheet = Image.new(
        "RGB",
        (width * 2 + 20, height * 2 + 20),
        (247, 248, 249),
    )
    for index, image in enumerate(contact_images):
        x = (index % 2) * (width + 20)
        y = (index // 2) * (height + 20)
        sheet.paste(image, (x, y))
    sheet.save(out_dir / "four_regions_contact_sheet.png")
    (out_dir / "region_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
