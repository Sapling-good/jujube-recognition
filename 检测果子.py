"""用训练好的权重批量检测图片中的青枣/果子。

用法：
    python 检测果子.py --source 图片素材
    python 检测果子.py --source 图片素材 --conf 0.25 --imgsz 1280
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / "models" / "jujube_yolov8n_best.pt"
DEFAULT_SOURCE = PROJECT_ROOT / "图片素材"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量检测图片中的青枣/果子")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="训练好的 YOLO 权重路径",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="待检测图片或图片目录",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument(
        "--project",
        type=Path,
        default=PROJECT_ROOT / "runs" / "fruit_detect",
        help="结果输出根目录",
    )
    parser.add_argument("--name", default="predict")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model.resolve()
    source = args.source.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"模型不存在：{model_path}")
    if not source.exists():
        raise FileNotFoundError(f"图片或目录不存在：{source}")

    model = YOLO(str(model_path))
    results = model.predict(
        source=str(source),
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=str(args.project.resolve()),
        name=args.name,
    )
    save_dir = getattr(results[0], "save_dir", None) if results else None
    print(f"\n检测完成，共处理 {len(results)} 张图片")
    if save_dir is not None:
        print(f"结果保存在: {save_dir}")


if __name__ == "__main__":
    main()
