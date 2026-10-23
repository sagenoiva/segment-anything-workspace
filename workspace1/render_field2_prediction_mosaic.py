#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build image mosaics and render a 60%-opacity class overlay."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.merge import merge


CLASS_COLORS = {
    1: (231, 76, 60),
    2: (243, 156, 18),
    3: (241, 196, 15),
    4: (46, 204, 113),
    5: (26, 188, 156),
    6: (52, 152, 219),
    7: (155, 89, 182),
    8: (230, 126, 34),
    9: (52, 73, 94),
    10: (142, 68, 173),
    13: (44, 62, 80),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tile-dir",
        default=r"output\band4_10m",
    )
    parser.add_argument(
        "--tile-list",
        default=(
            r"workspace13_train_test"
            r"\test_features\feature_summary.json"
        ),
    )
    parser.add_argument(
        "--prediction-mosaic",
        default=(
            r"workspace13_train_test\improved"
            r"\test_prediction\predicted_class_mosaic.tif"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace13_train_test\improved\visualization",
    )
    parser.add_argument("--alpha", type=float, default=0.60)
    return parser.parse_args()


def load_font(size, bold=False):
    names = (
        ["msyhbd.ttc", "msyh.ttc"]
        if bold
        else ["msyh.ttc", "simhei.ttf"]
    )
    for name in names:
        path = Path(r"C:\Windows\Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def stretch_rgb(data):
    data = data.astype(np.float32)
    low = np.percentile(data, 2, axis=(1, 2), keepdims=True)
    high = np.percentile(data, 98, axis=(1, 2), keepdims=True)
    stretched = (data - low) / np.maximum(high - low, 1e-6)
    return (np.clip(stretched, 0, 1) * 255).astype(np.uint8).transpose(
        1,
        2,
        0,
    )


def class_color_image(classes):
    rgb = np.full((*classes.shape, 3), (239, 241, 243), dtype=np.uint8)
    for class_value, color in CLASS_COLORS.items():
        rgb[classes == class_value] = color
    return rgb


def overlay_image(rgb, classes, alpha):
    rendered = rgb.astype(np.float32).copy()
    for class_value, color in CLASS_COLORS.items():
        mask = classes == class_value
        rendered[mask] = (
            rendered[mask] * (1.0 - alpha)
            + np.asarray(color, dtype=np.float32) * alpha
        )
    return np.clip(rendered, 0, 255).astype(np.uint8)


def add_title_and_legend(image, title, out_path):
    width, height = image.size
    legend_width = 250
    title_height = 64
    canvas = Image.new(
        "RGB",
        (width + legend_width, height + title_height),
        (248, 249, 250),
    )
    canvas.paste(image, (0, title_height))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(28, bold=True)
    item_font = load_font(18)
    draw.text((18, 15), title, font=title_font, fill=(25, 31, 36))

    legend_x = width + 20
    legend_y = title_height + 24
    draw.text(
        (legend_x, legend_y),
        "预测类别",
        font=load_font(22, bold=True),
        fill=(25, 31, 36),
    )
    legend_y += 44
    for class_value, color in CLASS_COLORS.items():
        draw.rectangle(
            (legend_x, legend_y, legend_x + 28, legend_y + 22),
            fill=color,
            outline=(50, 55, 60),
        )
        draw.text(
            (legend_x + 40, legend_y),
            f"类别 {class_value}",
            font=item_font,
            fill=(35, 40, 45),
        )
        legend_y += 34
    canvas.save(out_path)


def main():
    args = parse_args()
    tile_dir = Path(args.tile_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tile_names = json.loads(
        Path(args.tile_list).read_text(encoding="utf-8")
    )["tiles"]

    tile_paths = [tile_dir / f"{tile_name}.tif" for tile_name in tile_names]
    missing = [str(path) for path in tile_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(missing)
    source_datasets = [rasterio.open(path) for path in tile_paths]
    try:
        image_mosaic, image_transform = merge(source_datasets)
        image_mosaic = image_mosaic.astype(np.uint16)
        profile = source_datasets[0].profile.copy()
        profile.update(
            transform=image_transform,
            height=image_mosaic.shape[1],
            width=image_mosaic.shape[2],
            driver="GTiff",
            dtype="uint16",
            count=image_mosaic.shape[0],
            compress="deflate",
            BIGTIFF="IF_SAFER",
        )
        with rasterio.open(
            out_dir / "original_mosaic.tif",
            "w",
            **profile,
        ) as destination:
            destination.write(image_mosaic)
    finally:
        for dataset in source_datasets:
            dataset.close()

    with rasterio.open(args.prediction_mosaic) as source:
        classes = source.read(1)
        prediction_transform = source.transform
    if classes.shape != image_mosaic.shape[1:]:
        raise ValueError(
            f"shape mismatch: image={image_mosaic.shape[1:]}, "
            f"prediction={classes.shape}"
        )
    if prediction_transform != image_transform:
        raise ValueError("image and prediction transforms do not match")

    rgb = stretch_rgb(image_mosaic[:3])
    class_rgb = class_color_image(classes)
    overlay_rgb = overlay_image(rgb, classes, args.alpha)

    Image.fromarray(rgb).save(out_dir / "original_mosaic.png")
    add_title_and_legend(
        Image.fromarray(class_rgb),
        "SAM + 高光谱预测类别图",
        out_dir / "predicted_class_map.png",
    )
    add_title_and_legend(
        Image.fromarray(overlay_rgb),
        f"原图与预测类别叠加（预测透明度 {args.alpha:.0%}）",
        out_dir / "overlay_60pct.png",
    )

    panel_width = 700
    panel_height = int(
        panel_width * rgb.shape[0] / rgb.shape[1]
    )
    labels = ["原图像", "预测类别图", "叠加图（60%透明度）"]
    panels = [rgb, class_rgb, overlay_rgb]
    margin = 24
    header = 70
    gap = 18
    canvas = Image.new(
        "RGB",
        (
            margin * 2 + panel_width * 3 + gap * 2,
            header + panel_height + margin,
        ),
        (247, 248, 249),
    )
    draw = ImageDraw.Draw(canvas)
    font = load_font(24, bold=True)
    for index, (label, panel) in enumerate(zip(labels, panels)):
        x = margin + index * (panel_width + gap)
        draw.text((x, 18), label, font=font, fill=(24, 29, 33))
        image = Image.fromarray(panel).resize(
            (panel_width, panel_height),
            Image.Resampling.LANCZOS,
        )
        canvas.paste(image, (x, header))
        draw.rectangle(
            (x, header, x + panel_width - 1, header + panel_height - 1),
            outline=(110, 116, 122),
            width=2,
        )
    canvas.save(out_dir / "comparison_panel.png")

    details = {
        "tiles": tile_names,
        "tile_count": len(tile_names),
        "mosaic_shape": list(image_mosaic.shape),
        "prediction_shape": list(classes.shape),
        "overlay_alpha": args.alpha,
        "original_tif": "original_mosaic.tif",
        "prediction_tif": str(Path(args.prediction_mosaic).resolve()),
        "outputs": [
            "original_mosaic.png",
            "predicted_class_map.png",
            "overlay_60pct.png",
            "comparison_panel.png",
        ],
    }
    (out_dir / "visualization_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
