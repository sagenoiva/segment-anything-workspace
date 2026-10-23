#!/usr/bin/env python
"""Create 512-pixel core windows with additional SAM context."""

import argparse
import json
from pathlib import Path

import rasterio
from rasterio.windows import Window


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default=r"F:\桌面\数据\源数据\band4_10m.tif",
    )
    parser.add_argument(
        "--out-dir",
        default=(
            r"workspace34_full_overlap_prediction"
            r"\overlap_windows"
        ),
    )
    parser.add_argument("--core-size", type=int, default=512)
    parser.add_argument("--context", type=int, default=64)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with rasterio.open(args.source) as source:
        for row_index, core_y in enumerate(
            range(0, source.height, args.core_size)
        ):
            for col_index, core_x in enumerate(
                range(0, source.width, args.core_size)
            ):
                core_width = min(
                    args.core_size,
                    source.width - core_x,
                )
                core_height = min(
                    args.core_size,
                    source.height - core_y,
                )
                window_x = max(0, core_x - args.context)
                window_y = max(0, core_y - args.context)
                window_right = min(
                    source.width,
                    core_x + core_width + args.context,
                )
                window_bottom = min(
                    source.height,
                    core_y + core_height + args.context,
                )
                window_width = window_right - window_x
                window_height = window_bottom - window_y
                window = Window(
                    window_x,
                    window_y,
                    window_width,
                    window_height,
                )
                data = source.read(window=window)
                transform = source.window_transform(window)
                tile_name = (
                    f"ov_r{row_index:03d}_c{col_index:03d}"
                )
                profile = source.profile.copy()
                profile.update(
                    height=window_height,
                    width=window_width,
                    transform=transform,
                    compress="lzw",
                    BIGTIFF="IF_SAFER",
                )
                with rasterio.open(
                    image_dir / f"{tile_name}.tif",
                    "w",
                    **profile,
                ) as destination:
                    destination.write(data)
                records.append(
                    {
                        "name": tile_name,
                        "row": row_index,
                        "col": col_index,
                        "core_x": core_x,
                        "core_y": core_y,
                        "core_width": core_width,
                        "core_height": core_height,
                        "window_x": window_x,
                        "window_y": window_y,
                        "window_width": window_width,
                        "window_height": window_height,
                        "core_offset_x": core_x - window_x,
                        "core_offset_y": core_y - window_y,
                    }
                )
                print(
                    f"{tile_name}: core={core_width}x{core_height} "
                    f"window={window_width}x{window_height}",
                    flush=True,
                )
        manifest = {
            "source": str(Path(args.source).resolve()),
            "core_size": args.core_size,
            "context_pixels": args.context,
            "tile_count": len(records),
            "source_size": [source.height, source.width],
            "crs": str(source.crs),
            "transform": list(source.transform),
            "tiles": records,
        }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "tile_count": len(records),
                "out_dir": str(out_dir.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
