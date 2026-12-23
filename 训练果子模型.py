from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_YAML = PROJECT_ROOT / "果子数据集" / "data.yaml"
DEFAULT_BASE_MODEL = "yolov8n.pt"


def resolve_dataset_root(data_yaml: Path) -> Path:
    with data_yaml.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    root = Path(config.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    return root


def collect_labeled_pairs(dataset_root: Path) -> list[tuple[Path, Path]]:
    images_root = dataset_root / "images"
    labels_root = dataset_root / "labels"
    pairs: list[tuple[Path, Path]] = []
    if not images_root.exists():
        return pairs
    for image_path in sorted(images_root.rglob("*")):
        if (
            not image_path.is_file()
            or image_path.suffix.lower() not in IMAGE_EXTENSIONS
        ):
            continue
        relative_image = image_path.relative_to(images_root)
        label_path = labels_root / relative_image.with_suffix(".txt")
        if label_path.exists():
            pairs.append((image_path.resolve(), label_path.resolve()))
    return pairs


def write_split_files(
    dataset_root: Path,
    pairs: list[tuple[Path, Path]],
    seed: int,
) -> tuple[int, int, int]:
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)

    val_count = max(1, round(total * 0.2)) if total >= 3 else 0
    test_count = max(1, round(total * 0.1)) if total >= 5 else 0
    while val_count + test_count >= total:
        if test_count > 0:
            test_count -= 1
        else:
            val_count -= 1
    train_count = total - val_count - test_count

    train_pairs = shuffled[:train_count]
    val_pairs = shuffled[train_count : train_count + val_count]
    test_pairs = shuffled[train_count + val_count :]

    split_dir = dataset_root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for filename, split_pairs in (
        ("train.txt", train_pairs),
        ("val.txt", val_pairs),
        ("test.txt", test_pairs),
    ):
        lines = [
            str(image_path).replace("\\", "/")
            for image_path, _ in split_pairs
        ]
        (split_dir / filename).write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
    return train_count, val_count, test_count


def main() -> None:
    parser = argparse.ArgumentParser(description="训练青枣/果子 YOLO 检测模型")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument(
        "--model",
        default=DEFAULT_BASE_MODEL,
        help=(
            "基础权重路径或 Ultralytics 模型名（默认 yolov8n.pt，"
            "本地不存在时会自动下载）"
        ),
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--box", type=float, default=8.0)
    parser.add_argument("--cls", type=float, default=0.5)
    parser.add_argument("--dfl", type=float, default=2.0)
    parser.add_argument("--degrees", type=float, default=10.0)
    parser.add_argument("--translate", type=float, default=0.1)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--shear", type=float, default=2.0)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--mixup", type=float, default=0.1)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="0 表示第一块 GPU")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--name", default="fruit_detect")
    parser.add_argument("--exist_ok", action="store_true")
    args = parser.parse_args()

    data_yaml = args.data.resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"找不到数据配置：{data_yaml}")
    model_path = Path(args.model)
    if (
        model_path.is_absolute() or model_path.parent != Path(".")
    ) and not model_path.exists():
        raise FileNotFoundError(f"找不到基础模型：{model_path}")

    dataset_root = resolve_dataset_root(data_yaml)
    pairs = collect_labeled_pairs(dataset_root)
    if len(pairs) < 2:
        print("当前数据集还不能训练：")
        print(f"  图片/标注对应数量：{len(pairs)}")
        print(f"  图片目录：{dataset_root / 'images'}")
        print(f"  标注目录：{dataset_root / 'labels'}")
        print("请先放入图片和同名 .txt 标注，再运行本脚本。")
        return
    train_count, val_count, test_count = write_split_files(
        dataset_root,
        pairs,
        args.seed,
    )

    print("开始训练：")
    print(f"  数据配置：{data_yaml}")
    print(f"  基础模型：{args.model}")
    print(f"  已配对样本：{len(pairs)}")
    print(
        f"  自动划分：训练 {train_count}，验证 {val_count}，测试 {test_count}"
    )
    print(f"  划分文件：{dataset_root / 'splits'}")
    print(f"  训练上限：{args.epochs}，早停 patience：{args.patience}")
    print(
        f"  优化器：{args.optimizer}，lr0：{args.lr0}，"
        f"warmup：{args.warmup_epochs}"
    )
    print(
        f"  损失权重：box={args.box}，cls={args.cls}，dfl={args.dfl}"
    )
    print(
        f"  几何增强：degrees={args.degrees}，translate={args.translate}，"
        f"scale={args.scale}，shear={args.shear}"
    )
    print(
        f"  混合增强：mosaic={args.mosaic}，mixup={args.mixup}，"
        f"close_mosaic={args.close_mosaic}"
    )

    model = YOLO(args.model)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        project=str(args.project),
        name=args.name,
        exist_ok=args.exist_ok,
        pretrained=True,
        optimizer=args.optimizer,
        lr0=args.lr0,
        momentum=0.9,
        warmup_epochs=args.warmup_epochs,
        warmup_bias_lr=0.0,
        box=args.box,
        cls=args.cls,
        dfl=args.dfl,
        cos_lr=True,
        amp=False,
        close_mosaic=args.close_mosaic,
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        shear=args.shear,
        fliplr=0.5,
        mosaic=args.mosaic,
        mixup=args.mixup,
    )

    print(f"\n训练完成，结果目录：{results.save_dir}")
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"训练结束但找不到最佳权重：{best_weights}")
    print("正在验证最佳权重...")
    best_model = YOLO(str(best_weights))
    metrics = best_model.val(data=str(data_yaml), device=args.device)
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"最佳权重：{best_weights}")


if __name__ == "__main__":
    main()
