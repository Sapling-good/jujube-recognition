"""无损去除 JPEG 中的 EXIF / XMP / IPTC / 厂商私有段等元数据。

只删除 APP1~APP15（保留 JFIF APP0、ICC APP2、Adobe APP14）和 COM 注释段，
图像熵编码数据原样保留，不做重新压缩，像素与原图完全一致。

用法：
    python tools/strip_jpeg_metadata.py 输入目录 输出目录
    python tools/strip_jpeg_metadata.py 单张图片.jpg 输出.jpg
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg"}


def strip_jpeg_metadata(data: bytes) -> bytes:
    """返回去除了 EXIF/XMP/IPTC/COM/厂商私有 APP 段的 JPEG 字节。"""
    if data[:2] != b"\xff\xd8":
        raise ValueError("不是有效的 JPEG 文件")
    out = bytearray(b"\xff\xd8")
    i = 2
    n = len(data)
    while i < n:
        if data[i] != 0xFF:
            raise ValueError("JPEG 标记结构异常")
        start = i
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            raise ValueError("JPEG 文件被截断")
        marker = data[i]
        i += 1

        if marker == 0xD9:  # EOI
            out += data[start:i]
            break
        if marker == 0xDA:  # SOS 之后是熵编码图像数据
            out += data[start:]
            break
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            out += data[start:i]
            continue

        if i + 2 > n:
            raise ValueError("JPEG 段被截断")
        seg_len = int.from_bytes(data[i : i + 2], "big")
        if seg_len < 2 or i + seg_len > n:
            raise ValueError("JPEG 段长度无效")
        end = i + seg_len
        payload = data[i + 2 : end]

        keep = True
        if marker == 0xFE:  # COM 注释
            keep = False
        elif 0xE0 <= marker <= 0xEF:  # APPn
            if marker == 0xE0:
                keep = payload.startswith(b"JFIF")
            elif marker == 0xE2:
                keep = payload.startswith(b"ICC_PROFILE")
            elif marker == 0xEE:  # Adobe
                keep = True
            else:
                keep = False

        if keep:
            out += data[start:end]
        i = end
    return bytes(out)


def strip_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        dst.write_bytes(strip_jpeg_metadata(src.read_bytes()))
        return
    dst.write_bytes(strip_jpeg_metadata(src.read_bytes()))


def main() -> int:
    parser = argparse.ArgumentParser(description="无损去除 JPEG 元数据")
    parser.add_argument("source", type=Path, help="JPEG 文件或目录")
    parser.add_argument("output", type=Path, help="输出文件或目录")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if source.is_file():
        strip_file(source, output)
        print(f"已处理: {source.name} -> {output}")
        return 0
    if not source.is_dir():
        raise FileNotFoundError(f"输入不存在: {source}")

    output.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        target = output / relative
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            strip_file(path, target)
            count += 1
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    print(f"已处理 {count} 张图片，输出目录: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
