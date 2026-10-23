import argparse
import os

import rasterio
from rasterio.windows import Window


def tile_offsets(length, tile_size, allow_partial_edges=False):
    """Return non-overlapping offsets, optionally with partial edge tiles."""
    if allow_partial_edges:
        return list(range(0, length, tile_size))

    offsets = []
    pos = 0
    while pos < length:
        offsets.append(min(pos, max(length - tile_size, 0)))
        pos += tile_size
    return offsets or [0]


def split(input_path, output_dir, tile_size, bands, allow_partial_edges=False):
    os.makedirs(output_dir, exist_ok=True)
    with rasterio.open(input_path) as ds:
        width, height = ds.width, ds.height
        crs = ds.crs
        dtype = ds.dtypes[0]
        nodata = ds.nodata
        dataset_tags = ds.tags()
        band_scales = tuple(ds.scales[band - 1] for band in bands)
        band_offsets = tuple(ds.offsets[band - 1] for band in bands)
        band_descriptions = tuple(ds.descriptions[band - 1] for band in bands)

        col_offsets = tile_offsets(width, tile_size, allow_partial_edges)
        row_offsets = tile_offsets(height, tile_size, allow_partial_edges)
        cols = len(col_offsets)
        rows = len(row_offsets)
        print(f"source: {input_path}")
        print(f"  size: {width}x{height}  bands={ds.count}  crs={crs}")
        print(f"  tiles: {rows}x{cols} = {rows * cols} ({tile_size}x{tile_size})")

        for r, y0 in enumerate(row_offsets):
            for c, x0 in enumerate(col_offsets):
                w = min(tile_size, width - x0)
                h = min(tile_size, height - y0)

                window = Window(x0, y0, w, h)
                transform = ds.window_transform(window)
                data = ds.read(bands, window=window)

                out_path = os.path.join(output_dir, f"tile_r{r:03d}_c{c:03d}.tif")
                with rasterio.open(
                    out_path,
                    "w",
                    driver="GTiff",
                    height=h,
                    width=w,
                    count=len(bands),
                    dtype=dtype,
                    crs=crs,
                    transform=transform,
                    nodata=nodata,
                    compress="lzw",
                ) as dst:
                    dst.write(data)
                    dst.scales = band_scales
                    dst.offsets = band_offsets
                    for output_band, description in enumerate(band_descriptions, start=1):
                        if description:
                            dst.set_band_description(output_band, description)
                    if dataset_tags:
                        dst.update_tags(**dataset_tags)
                print(f"  {os.path.basename(out_path)}  {w}x{h}")

    print(f"\nSaved {rows * cols} tiles to: {output_dir}")


def main():

    input_file = [r"E:\code_python\orbook\segment-anything\img\340822000061_2025_0.5m.tif",
                      r"E:\code_python\orbook\segment-anything\img\340822000072_2025_0.5m.tif",
                      r"E:\code_python\orbook\segment-anything\img\340826000170_2025_0.5m.tif",
                      r"E:\code_python\orbook\segment-anything\img\340827000021_2025_0.5m.tif",
                      r"E:\code_python\orbook\segment-anything\img\fix_tif.tif"]
    output_dir = [r"E:\code_python\orbook\segment-anything\output\340822000061_2025_0.5m",
                      r"E:\code_python\orbook\segment-anything\output\340822000072_2025_0.5m",
                      r"E:\code_python\orbook\segment-anything\output\340826000170_2025_0.5m",
                      r"E:\code_python\orbook\segment-anything\output\340827000021_2025_0.5m",
                      r"E:\code_python\orbook\segment-anything\output\340881000096_2025_0.5m"]
    tile_size = 512
    bands = 3
    for input,output in zip(input_file, output_dir):
        split(input, output, tile_size, list(range(1, bands + 1)))

if __name__ == "__main__":
    main()
