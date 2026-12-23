"""Display the computer front camera with optional save and fullscreen controls."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SNAPSHOT_DIR = SCRIPT_DIR / "前置摄像头截图"
WINDOW_NAME = "FrontCameraPreview"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="打开并显示电脑前置摄像头画面",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="摄像头编号；留空时自动尝试 0～5",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="启动时不镜像画面",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=DEFAULT_SNAPSHOT_DIR,
        help="按 S 保存截图的目录",
    )
    parser.add_argument(
        "--check-camera",
        action="store_true",
        help="只检查摄像头能否读取画面，不打开预览窗口",
    )
    return parser.parse_args()


def backend_candidates() -> list[tuple[int, str]]:
    if sys.platform == "win32":
        return [
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_MSMF, "Media Foundation"),
            (cv2.CAP_ANY, "OpenCV Auto"),
        ]
    return [(cv2.CAP_ANY, "OpenCV Auto")]


def read_first_frame(
    camera: cv2.VideoCapture,
    attempts: int = 8,
) -> tuple[bool, object | None]:
    frame = None
    for attempt in range(attempts):
        ok, candidate = camera.read()
        if ok and candidate is not None and candidate.size:
            return True, candidate
        if attempt + 1 < attempts:
            time.sleep(0.1)
    return False, frame


def open_camera(
    index: int,
    width: int,
    height: int,
    fps: int,
) -> tuple[cv2.VideoCapture | None, object | None, str]:
    for backend, backend_name in backend_candidates():
        camera = cv2.VideoCapture(index, backend)
        if not camera.isOpened():
            camera.release()
            continue

        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        camera.set(cv2.CAP_PROP_FPS, fps)

        ok, first_frame = read_first_frame(camera)
        if ok:
            return camera, first_frame, backend_name
        camera.release()
    return None, None, ""


def open_first_available(
    indices: list[int],
    width: int,
    height: int,
    fps: int,
) -> tuple[cv2.VideoCapture | None, object | None, int | None, str]:
    for index in indices:
        print(f"正在尝试摄像头 index={index} ...")
        camera, frame, backend_name = open_camera(index, width, height, fps)
        if camera is not None:
            return camera, frame, index, backend_name
    return None, None, None, ""


def draw_status(
    frame: object,
    index: int,
    backend_name: str,
    fps: float,
    mirrored: bool,
) -> object:
    display = frame.copy()
    height, width = display.shape[:2]
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (width, 62), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)

    cv2.putText(
        display,
        f"Camera {index} | {backend_name} | {width}x{height} | {fps:.1f} FPS",
        (14, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    mirror_text = "ON" if mirrored else "OFF"
    cv2.putText(
        display,
        f"Mirror {mirror_text} | M: Mirror | F: Fullscreen | S: Snapshot | Q/Esc: Exit",
        (14, 51),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return display


def save_snapshot(frame: object, snapshot_dir: Path) -> Path:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    filename = datetime.now().strftime("front_camera_%Y%m%d_%H%M%S_%f.jpg")
    path = snapshot_dir / filename
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise OSError("截图编码失败")
    path.write_bytes(encoded.tobytes())
    return path


def run_preview(args: argparse.Namespace) -> int:
    indices = (
        [args.camera_index]
        if args.camera_index is not None
        else [0, 1, 2, 3, 4, 5]
    )
    camera, first_frame, index, backend_name = open_first_available(
        indices,
        args.width,
        args.height,
        args.fps,
    )
    if camera is None or first_frame is None or index is None:
        print("错误：没有找到可用的电脑摄像头。")
        print("请关闭其他正在使用摄像头的程序，或指定 --camera-index。")
        return 2

    actual_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(
        f"摄像头已打开：index={index}，后端={backend_name}，"
        f"画面={actual_width}x{actual_height}"
    )

    if args.check_camera:
        camera.release()
        print("摄像头检查成功。")
        return 0

    mirrored = not args.no_mirror
    fullscreen = False
    frame = first_frame
    last_time = time.perf_counter()
    smoothed_fps = 0.0
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(
        WINDOW_NAME,
        max(480, actual_width),
        max(320, actual_height),
    )

    try:
        while True:
            now = time.perf_counter()
            delta = now - last_time
            last_time = now
            if delta > 0:
                instant_fps = 1.0 / delta
                smoothed_fps = (
                    instant_fps
                    if smoothed_fps == 0.0
                    else smoothed_fps * 0.9 + instant_fps * 0.1
                )

            ok, current = camera.read()
            if not ok or current is None:
                print("错误：摄像头画面读取中断。")
                return 3

            frame = current
            if mirrored:
                frame = cv2.flip(frame, 1)
            display = draw_status(
                frame,
                index,
                backend_name,
                smoothed_fps,
                mirrored,
            )
            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("m"), ord("M")):
                mirrored = not mirrored
            if key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    (
                        cv2.WINDOW_FULLSCREEN
                        if fullscreen
                        else cv2.WINDOW_NORMAL
                    ),
                )
            if key in (ord("s"), ord("S")):
                try:
                    snapshot_path = save_snapshot(frame, args.snapshot_dir)
                    print(f"截图已保存：{snapshot_path}")
                except OSError as exc:
                    print(f"截图保存失败：{exc}")
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("前置摄像头预览已退出。")
    return 0


def main() -> int:
    return run_preview(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
