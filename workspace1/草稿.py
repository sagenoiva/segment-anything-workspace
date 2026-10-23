from segment_anything import sam_model_registry, SamPredictor

sam = sam_model_registry["vit_h"](checkpoint="./sam_vit_h_4b8939.pth")
print("SAM loaded!")


# ---------------------------------------------------------------------------
# 诊断 / 修复 GeoTIFF：ArcGIS Pro 打不开 .tif 的原因排查
# ---------------------------------------------------------------------------
import struct
import rasterio


# TIFF 常用标签号
_TAG = {
    256: "ImageWidth", 257: "ImageLength", 258: "BitsPerSample",
    259: "Compression", 262: "Photometric", 273: "StripOffsets",
    277: "SamplesPerPixel", 278: "RowsPerStrip", 279: "StripByteCounts",
    284: "PlanarConfig", 339: "SampleFormat",
    33550: "ModelPixelScale", 33922: "ModelTiepoint",
    34735: "GeoKeyDirectory", 42113: "GDAL_NODATA",
}


def _iter_ifd_entries(path):
    """解析经典 TIFF 的 IFD，逐个 yield (tag, type, count, value, endian)。"""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            raise ValueError("不是有效的 TIFF 文件（头部太短）")
        endian = "<" if head[:2] == b"II" else ">"
        magic = struct.unpack(endian + "H", head[2:4])[0]
        if magic == 43:
            raise NotImplementedError("BigTIFF 暂未处理，请改用 gdal/tifffile")
        if magic != 42:
            raise ValueError(f"magic={magic}，不是 TIFF 文件")
        ifd_offset = struct.unpack(endian + "I", head[4:8])[0]

        f.seek(ifd_offset)
        n = struct.unpack(endian + "H", f.read(2))[0]
        for i in range(n):
            f.seek(ifd_offset + 2 + i * 12)
            tag, typ, cnt, val = struct.unpack(endian + "HHII", f.read(12))
            yield tag, typ, cnt, val, endian


def _inline_ushort(endian, val):
    """从 4 字节 value 字段里取出内联的单个 SHORT 值。"""
    return val & 0xFFFF if endian == "<" else (val >> 16) & 0xFFFF


def diagnose_tif(path):
    """诊断 GeoTIFF 打不开的原因。

    先用 rasterio 尝试打开；若失败则直接解析 IFD，
    检查 SampleFormat 等标签数量与波段数是否一致。
    """
    info = {"path": path, "openable": False, "reason": None, "raw": {}}

    try:
        with rasterio.open(path) as ds:
            info["openable"] = True
            info["info"] = {
                "width": ds.width, "height": ds.height, "count": ds.count,
                "dtype": ds.dtypes, "crs": str(ds.crs),
                "transform": list(ds.transform), "compression": str(ds.compression),
            }
            return info
    except Exception as e:  # noqa: BLE001 —— 这里就是要捕获“打不开”的原因
        info["reason"] = str(e)

    # 直接读 IFD 找根因
    spp = None
    sf = None
    for tag, typ, cnt, val, endian in _iter_ifd_entries(path):
        info["raw"][tag] = {"type": typ, "count": cnt, "value": val}
        if tag == 277:
            spp = _inline_ushort(endian, val)  # 波段数存的是内联值
        if tag == 339:
            sf = cnt  # SampleFormat 的“数量”就是该标签的 count

    if spp is not None and sf is not None and sf != spp:
        info["reason"] = (
            f"波段数 SamplesPerPixel={spp}，但 SampleFormat 标签只有 {sf} 个值"
            f"（应为 {spp} 个）。这就是 rasterio / GDAL / ArcGIS Pro 报"
            f" \"Incorrect count for SampleFormat\" 的原因。"
        )
    return info


def fix_sampleformat(path, out_path=None):
    """修复 SampleFormat 标签数量与波段数不一致的问题。

    某些切图/拼接工具写出的 4 波段(RGBA) GeoTIFF 里，SampleFormat 只写了
    3 个值，导致 libtiff/GDAL/rasterio/ArcGIS Pro 无法打开。
    本函数把 SampleFormat 补全为与 SamplesPerPixel 一致，默认补 1（无符号整型）。

    path      : 源文件（就地修复）
    out_path  : 若提供，则写出到新文件而不改动源文件
    返回修复说明字符串。
    """
    target = out_path if out_path else path
    if out_path:
        with open(path, "rb") as fin, open(out_path, "wb") as fout:
            fout.write(fin.read())

    spp = None          # SamplesPerPixel（波段数）
    sf_entry = None     # SampleFormat 标签条目 (entry_pos, type, count)
    with open(target, "rb") as f:
        head = f.read(8)
        endian = "<" if head[:2] == b"II" else ">"
        magic = struct.unpack(endian + "H", head[2:4])[0]
        if magic != 42:
            raise ValueError("仅支持经典 TIFF")
        ifd = struct.unpack(endian + "I", head[4:8])[0]
        f.seek(ifd)
        n = struct.unpack(endian + "H", f.read(2))[0]
        for i in range(n):
            pos = ifd + 2 + i * 12
            f.seek(pos)
            tag, typ, cnt, val = struct.unpack(endian + "HHII", f.read(12))
            if tag == 277:
                spp = _inline_ushort(endian, val)  # 波段数存的是内联值
            if tag == 339:
                sf_entry = (pos, typ, cnt)

    if spp is None or sf_entry is None:
        return "未找到 SamplesPerPixel 或 SampleFormat 标签，无需/无法修复"

    pos, typ, cnt = sf_entry
    if cnt == spp:
        return "SampleFormat 数量已与波段数一致，无需修复"
    if typ != 3:  # SHORT
        return f"SampleFormat 类型异常(type={typ})，跳过"

    # 在文件末尾追加 spp 个 SHORT（值全为 1），并把标签的 offset 指过去
    with open(target, "r+b") as f:
        f.seek(0, 2)
        new_off = f.tell()
        f.write(struct.pack(endian + f"{spp}H", *([1] * spp)))
        # count 字段：entry 偏移 +4
        f.seek(pos + 4)
        f.write(struct.pack(endian + "I", spp))
        # value/offset 字段：entry 偏移 +8
        f.seek(pos + 8)
        f.write(struct.pack(endian + "I", new_off))

    # 验证
    with rasterio.open(target) as ds:
        ok = f"修复完成：{ds.width}x{ds.height}, {ds.count} 波段, crs={ds.crs}"
    return ok


if __name__ == "__main__":
    import sys

    p = sys.argv[1] if len(sys.argv) > 1 else (
        r"./img/340881000096_2025_0.5m.tif"
    )
    print(diagnose_tif(p))
    fix_sampleformat(p,r"E:\code_python\orbook\segment-anything\img\fix_tif.tif")
