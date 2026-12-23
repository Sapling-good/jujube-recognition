from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "模型" / "jujube-world-v2.onnx"
SOURCE = PROJECT_ROOT / "图片素材"
OUTPUT_ROOT = PROJECT_ROOT / "runs" / "yolo_world"


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"模型不存在: {MODEL_PATH}")
    if not SOURCE.exists():
        raise FileNotFoundError(f"图片目录不存在: {SOURCE}")

    model = YOLO(str(MODEL_PATH), task="detect")
    model.predict(
        source=str(SOURCE),
        conf=0.10,
        imgsz=1280,
        batch=1,
        save=True,
        project=str(OUTPUT_ROOT),
        name="predict",
    )
    print(f"\n检测完成，结果保存在: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
