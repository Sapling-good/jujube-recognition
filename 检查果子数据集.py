"""检查果子数据集的图片/标注配对与 YOLO 标注格式。

用法：
    python 检查果子数据集.py
"""

from __future__ import annotations

import argparse
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查果子数据集")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "果子数据集",
        help="数据集根目录（含 images 和 labels）",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = args.dataset.resolve()
    images_dir = dataset / "images"
    labels_dir = dataset / "labels"
    if not images_dir.is_dir():
        print(f"缺少图片目录: {images_dir}")
        print("请先从 GitHub Releases 下载数据集并解压到 果子数据集/ 下。")
        return 1

    image_files = sorted(
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    label_files = sorted(
        p for p in labels_dir.iterdir() if p.is_file() and p.suffix == ".txt"
    )
    image_stems = {p.stem for p in image_files}
    label_stems = {p.stem for p in label_files}

    missing_labels = sorted(image_stems - label_stems)
    orphan_labels = sorted(label_stems - image_stems)
    errors: list[str] = []
    total_boxes = 0
    empty_labels = 0
    class_ids: set[int] = set()

    for label in label_files:
        lines = [
            line.strip()
            for line in label.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not lines:
            empty_labels += 1
            continue
        for line_no, line in enumerate(lines, 1):
            parts = line.split()
            if len(parts) != 5:
                errors.append(f"{label.name}:{line_no} 应为 5 列，实际 {len(parts)} 列")
                continue
            try:
                cls = int(parts[0])
                x, y, w, h = (float(v) for v in parts[1:])
            except ValueError:
                errors.append(f"{label.name}:{line_no} 存在非数字内容")
                continue
            class_ids.add(cls)
            if cls != 0:
                errors.append(f"{label.name}:{line_no} 类别应为 0，实际 {cls}")
            if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)):
                errors.append(f"{label.name}:{line_no} 坐标不在 0~1 范围")
            if w <= 0 or h <= 0:
                errors.append(f"{label.name}:{line_no} 宽或高必须大于 0")
            total_boxes += 1

    print(f"数据集目录: {dataset}")
    print(f"图片数量  : {len(image_files)}")
    print(f"标注数量  : {len(label_files)}")
    print(f"标注目标数: {total_boxes}")
    print(f"空标注图片: {empty_labels}")
    print(f"出现类别  : {sorted(class_ids)}")
    if missing_labels:
        print(f"缺少标注的图片（{len(missing_labels)}）: {missing_labels[:10]}")
    if orphan_labels:
        print(f"没有对应图片的标注（{len(orphan_labels)}）: {orphan_labels[:10]}")
    if errors:
        print(f"格式错误（{len(errors)}）:")
        for item in errors[:20]:
            print(f"  - {item}")

    ok = bool(image_files) and not missing_labels and not orphan_labels and not errors
    print("检查结果:", "通过" if ok else "未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
