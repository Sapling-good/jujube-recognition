"""果子实时检测：支持 RealSense 深度测距、OpenCV 和 FFmpeg 摄像头取流。

直接运行: python "PLC通讯版/实时检测 - 双目 - PLC版.py"
Esc 或 Q 退出。
"""
from __future__ import annotations

import argparse
import atexit
import ctypes
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from plc_comm import (
    DEFAULT_PHOTO_DIR,
    PhotoCaptureMode,
    PlcCommandResult,
    PlcControlCommandCode,
    PlcControlError,
    PlcControlState,
    PlcPublisher,
    load_plc_config,
)


_HIDDEN_CONSOLE: int | None = None


def restore_console_window() -> None:
    global _HIDDEN_CONSOLE
    if sys.platform == "win32" and _HIDDEN_CONSOLE:
        ctypes.windll.user32.ShowWindow(_HIDDEN_CONSOLE, 5)  # SW_SHOW
        _HIDDEN_CONSOLE = None


def hide_console_window() -> None:
    global _HIDDEN_CONSOLE
    if sys.platform != "win32":
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32.GetConsoleWindow.restype = ctypes.c_void_p
    user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
    user32.IsWindowVisible.restype = ctypes.c_int
    user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
    user32.ShowWindow.restype = ctypes.c_int
    hwnd = kernel32.GetConsoleWindow()
    if hwnd and user32.IsWindowVisible(hwnd):
        _HIDDEN_CONSOLE = hwnd
        user32.ShowWindow(hwnd, 0)  # SW_HIDE
        atexit.register(restore_console_window)


if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()
    if __name__ == "__main__" and not {
        "--no-fullscreen",
        "--check-camera",
        "--help",
        "-h",
    }.intersection(sys.argv[1:]):
        hide_console_window()

import cv2
import numpy as np
import pyrealsense2 as rs
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = (
    PROJECT_ROOT.parent / "models" / "jujube_yolov8n_best.pt"
)
DEFAULT_CAMERA_NAMES = ["Intel(R) RealSense(TM) Depth Camera 415  RGB"]
FONT_PATH = next(
    (
        path
        for path in (
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simsun.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
        )
        if Path(path).exists()
    ),
    None,
)
_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_PRESSED_KEYS: set[int] = set()

TextItem = tuple[str, tuple[int, int], tuple[int, int, int], int]


@dataclass(frozen=True)
class FrozenDetectionResult:
    annotated: np.ndarray
    counter: Counter[str]
    targets: tuple[tuple[float, float, float, float], ...]
    texts: tuple[TextItem, ...]


def get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = (
            ImageFont.truetype(FONT_PATH, size)
            if FONT_PATH
            else ImageFont.load_default()
        )
    return _FONT_CACHE[size]


def draw_texts(
    image: np.ndarray,
    items: list[TextItem],
) -> np.ndarray:
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    for text, position, bgr_color, size in items:
        rgb_color = (bgr_color[2], bgr_color[1], bgr_color[0])
        draw.text(
            position,
            text,
            font=get_font(size),
            fill=rgb_color,
            stroke_width=1,
            stroke_fill=(0, 0, 0),
        )
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def deproject_pixel_to_camera(
    intrinsics: rs.intrinsics,
    u: float,
    v: float,
    depth_m: float,
) -> tuple[float, float, float]:
    """Convert an aligned color pixel and metric depth to camera XYZ."""
    x, y, z = rs.rs2_deproject_pixel_to_point(
        intrinsics,
        [float(u), float(v)],
        float(depth_m),
    )
    return float(x), float(y), float(z)


def set_windows_fullscreen(window_name: str) -> tuple[int, int] | None:
    """Turn an existing HighGUI window into a borderless native fullscreen window."""
    if sys.platform != "win32":
        return None

    from ctypes import wintypes

    class MonitorInfo(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.EnumWindows.argtypes = [
        ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM),
        wintypes.LPARAM,
    ]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [
        wintypes.HWND,
        wintypes.LPWSTR,
        ctypes.c_int,
    ]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    user32.GetMonitorInfoW.argtypes = [
        wintypes.HMONITOR,
        ctypes.POINTER(MonitorInfo),
    ]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL

    set_window_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
    set_window_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    set_window_long.restype = ctypes.c_ssize_t

    current_pid = os.getpid()
    current_hwnd = 0

    enum_windows_proc = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HWND,
        wintypes.LPARAM,
    )

    @enum_windows_proc
    def find_current_window(hwnd: int, _: int) -> bool:
        nonlocal current_hwnd
        process_id = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
        if process_id.value != current_pid:
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        title = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, title, length + 1)
        if title.value == window_name:
            current_hwnd = hwnd
            return False
        return True

    user32.EnumWindows(find_current_window, 0)
    hwnd = current_hwnd
    if not hwnd:
        return None

    monitor = user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
    info = MonitorInfo()
    info.cbSize = ctypes.sizeof(MonitorInfo)
    if not monitor or not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        return None

    left = info.rcMonitor.left
    top = info.rcMonitor.top
    width = info.rcMonitor.right - left
    height = info.rcMonitor.bottom - top
    ws_popup = 0x80000000
    ws_visible = 0x10000000
    swp_framechanged = 0x0020
    swp_showwindow = 0x0040
    if not set_window_long(hwnd, -16, ws_popup | ws_visible):  # GWL_STYLE
        return None
    if not user32.SetWindowPos(
        hwnd,
        wintypes.HWND(-1),  # HWND_TOPMOST
        left,
        top,
        width,
        height,
        swp_framechanged | swp_showwindow,
    ):
        return None
    return width, height


def set_windows_windowed(
    window_name: str,
    width: int,
    height: int,
) -> tuple[int, int] | None:
    """Restore a HighGUI window with a normal frame and center it."""
    if sys.platform != "win32":
        return None

    from ctypes import wintypes

    class MonitorInfo(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.FindWindowW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
    ]
    user32.FindWindowW.restype = wintypes.HWND
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    user32.GetMonitorInfoW.argtypes = [
        wintypes.HMONITOR,
        ctypes.POINTER(MonitorInfo),
    ]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL

    set_window_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
    set_window_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    set_window_long.restype = ctypes.c_ssize_t

    hwnd = user32.FindWindowW(None, window_name)
    if not hwnd:
        return None

    monitor = user32.MonitorFromWindow(hwnd, 2)
    info = MonitorInfo()
    info.cbSize = ctypes.sizeof(MonitorInfo)
    if not monitor or not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        return None

    work_width = info.rcWork.right - info.rcWork.left
    work_height = info.rcWork.bottom - info.rcWork.top
    width = max(320, min(int(width), work_width))
    height = max(240, min(int(height), work_height))
    left = info.rcWork.left + (work_width - width) // 2
    top = info.rcWork.top + (work_height - height) // 2

    ws_overlapped_window = 0x00CF0000
    ws_visible = 0x10000000
    swp_framechanged = 0x0020
    swp_showwindow = 0x0040
    set_window_long(hwnd, -16, ws_overlapped_window | ws_visible)
    if not user32.SetWindowPos(
        hwnd,
        wintypes.HWND(-2),  # HWND_NOTOPMOST
        left,
        top,
        width,
        height,
        swp_framechanged | swp_showwindow,
    ):
        return None
    return width, height


def windows_shortcut_pressed_once(window_name: str, virtual_key: int) -> bool:
    """Return True once for a physical Windows key press in our window."""
    if sys.platform != "win32":
        return False

    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.FindWindowW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
    ]
    user32.FindWindowW.restype = wintypes.HWND
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_uint]
    user32.GetAncestor.restype = wintypes.HWND
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short

    hwnd = user32.FindWindowW(None, window_name)
    foreground = user32.GetForegroundWindow()
    if not hwnd or not foreground or user32.GetAncestor(foreground, 2) != hwnd:
        _PRESSED_KEYS.discard(virtual_key)
        return False

    is_down = bool(user32.GetAsyncKeyState(virtual_key) & 0x8000)
    if not is_down:
        _PRESSED_KEYS.discard(virtual_key)
        return False
    if virtual_key in _PRESSED_KEYS:
        return False

    _PRESSED_KEYS.add(virtual_key)
    return True


def fit_small_window(
    source_width: int,
    source_height: int,
    maximum_width: int,
) -> tuple[int, int]:
    width = max(320, min(int(source_width), int(maximum_width)))
    height = max(240, round(source_height * width / source_width))
    return width, height


class RealSenseCamera:
    """同步读取 RealSense 彩色流，并将深度图对齐到彩色画面。"""

    def __init__(self, width: int, height: int, fps: int) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.first_frame: tuple[np.ndarray, np.ndarray] | None = None
        self.last_depth: np.ndarray | None = None
        self.intrinsics: rs.intrinsics | None = None
        self.pipeline = rs.pipeline()
        self.started = False
        try:
            config = rs.config()
            config.enable_stream(
                rs.stream.color,
                width,
                height,
                rs.format.bgr8,
                fps,
            )
            config.enable_stream(
                rs.stream.depth,
                width,
                height,
                rs.format.z16,
                fps,
            )
            profile = self.pipeline.start(config)
            self.started = True
            self.align = rs.align(rs.stream.color)
            color_profile = (
                profile.get_stream(rs.stream.color)
                .as_video_stream_profile()
            )
            self.intrinsics = color_profile.get_intrinsics()
            depth_sensor = profile.get_device().first_depth_sensor()
            self.depth_scale = depth_sensor.get_depth_scale()
            self.first_frame = self._read_frame()
        except Exception:
            self.release()
            raise

    def _read_frame(self) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            frames = self.pipeline.wait_for_frames(5000)
        except RuntimeError:
            return None
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        if not color_frame or not depth_frame:
            return None
        color = np.asanyarray(color_frame.get_data()).copy()
        depth = np.asanyarray(depth_frame.get_data()).copy()
        return color, depth

    def isOpened(self) -> bool:
        return self.first_frame is not None

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.first_frame is not None:
            color, depth = self.first_frame
            self.first_frame = None
        else:
            result = self._read_frame()
            if result is None:
                return False, None
            color, depth = result
        self.last_depth = depth
        return True, color

    def distance_at_box(
        self,
        box: tuple[int, int, int, int],
    ) -> float | None:
        """返回检测框中央区域有效深度的中位数，单位为米。"""
        if self.last_depth is None:
            return None
        image_height, image_width = self.last_depth.shape[:2]
        x1, y1, x2, y2 = box
        x1 = max(0, min(x1, image_width - 1))
        y1 = max(0, min(y1, image_height - 1))
        x2 = max(x1 + 1, min(x2, image_width))
        y2 = max(y1 + 1, min(y2, image_height))

        margin_x = max(1, (x2 - x1) // 4)
        margin_y = max(1, (y2 - y1) // 4)
        roi = self.last_depth[
            y1 + margin_y : y2 - margin_y,
            x1 + margin_x : x2 - margin_x,
        ]
        if roi.size == 0:
            roi = self.last_depth[y1:y2, x1:x2]
        valid_depths = roi[roi > 0]
        if valid_depths.size < 3:
            return None
        return float(np.median(valid_depths) * self.depth_scale)

    def point_at_box(
        self,
        box: tuple[int, int, int, int],
    ) -> tuple[float, float, float] | None:
        """Return XYZ in meters with Y positive upward."""
        depth_m = self.distance_at_box(box)
        if depth_m is None or self.intrinsics is None or self.last_depth is None:
            return None

        image_height, image_width = self.last_depth.shape[:2]
        x1, y1, x2, y2 = box
        u = min(max((x1 + x2) * 0.5, 0.0), image_width - 1.0)
        v = min(max((y1 + y2) * 0.5, 0.0), image_height - 1.0)
        point = deproject_pixel_to_camera(self.intrinsics, u, v, depth_m)
        if not all(np.isfinite(value) for value in point):
            return None
        x, y_down, z = point
        return x, -y_down, z

    def get(self, property_id: int) -> float:
        if property_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if property_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if property_id == cv2.CAP_PROP_FPS:
            return float(self.fps)
        return 0.0

    def set(self, property_id: int, value: float) -> bool:
        return True

    def release(self) -> None:
        if self.started:
            try:
                self.pipeline.stop()
            except RuntimeError:
                pass
            self.started = False


class FFmpegCamera:
    """通过 FFmpeg DirectShow 按设备名读取摄像头。"""

    def __init__(
        self,
        ffmpeg_path: str,
        device_name: str,
        width: int,
        height: int,
        fps: int,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_size = width * height * 3
        self.first_frame: np.ndarray | None = None
        command = [
            ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "dshow",
            "-rtbufsize",
            "256M",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            f"video={device_name}",
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
        )
        self.first_frame = self._read_frame()
        if self.first_frame is None:
            self.release()

    def _read_frame(self) -> np.ndarray | None:
        if not self.process.stdout:
            return None
        data = self.process.stdout.read(self.frame_size)
        if not data or len(data) != self.frame_size:
            return None
        return np.frombuffer(data, dtype=np.uint8).reshape(
            self.height,
            self.width,
            3,
        )

    def isOpened(self) -> bool:
        return self.first_frame is not None

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.first_frame is not None:
            frame = self.first_frame
            self.first_frame = None
            return True, frame
        frame = self._read_frame()
        return (frame is not None), frame

    def get(self, property_id: int) -> float:
        if property_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if property_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if property_id == cv2.CAP_PROP_FPS:
            return float(self.fps)
        return 0.0

    def set(self, property_id: int, value: float) -> bool:
        return True

    def release(self) -> None:
        process = getattr(self, "process", None)
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)


def open_with_ffmpeg(
    names: list[str],
    width: int,
    height: int,
    fps: int,
) -> tuple[FFmpegCamera | None, str]:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return None, "未找到 ffmpeg"
    for name in names:
        print(f"尝试摄像头设备：{name}")
        camera = FFmpegCamera(ffmpeg_path, name, width, height, fps)
        if camera.isOpened():
            return camera, name
        camera.release()
    return None, "FFmpeg 未打开任何摄像头"


def open_with_realsense(
    width: int,
    height: int,
    fps: int,
) -> tuple[RealSenseCamera | None, str]:
    try:
        camera = RealSenseCamera(width, height, fps)
    except Exception as exc:
        print(f"RealSense 深度相机不可用：{exc}")
        return None, "RealSense 未打开"
    if camera.isOpened():
        return camera, "Intel RealSense D415（彩色 + 深度）"
    camera.release()
    return None, "RealSense 未读到同步画面"


def open_with_opencv(
    indices: list[int],
    width: int,
    height: int,
    fps: int,
) -> tuple[cv2.VideoCapture | None, str]:
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for index in indices:
        for backend in backends:
            camera = cv2.VideoCapture(index, backend)
            if not camera.isOpened():
                camera.release()
                continue
            camera.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*"MJPG"),
            )
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            camera.set(cv2.CAP_PROP_FPS, fps)
            for attempt in range(8):
                ok, _ = camera.read()
                if ok:
                    return camera, f"OpenCV index={index}"
                if attempt + 1 < 8:
                    time.sleep(0.1)
            camera.release()
    return None, "OpenCV 未打开任何摄像头"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="果子实时 YOLO 检测")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--camera-name",
        action="append",
        help="FFmpeg 摄像头设备名，可重复指定",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        help="优先尝试的 OpenCV 摄像头编号",
    )
    parser.add_argument("--conf", type=float, default=0.7)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--camera-source",
        choices=("auto", "realsense", "front"),
        default="auto",
        help=(
            "摄像头来源：auto 自动选择，realsense 只用双目深度相机，"
            "front 只用电脑前置摄像头"
        ),
    )
    parser.add_argument("--no-fullscreen", action="store_true")
    parser.add_argument(
        "--small-window",
        action="store_true",
        help="启动后使用小窗，默认宽度 960 像素",
    )
    parser.add_argument(
        "--small-width",
        type=int,
        default=960,
        help="小窗的最大显示宽度，默认 960 像素",
    )
    parser.add_argument(
        "--plc-config",
        type=Path,
        default=PROJECT_ROOT / "plc_config.json",
        help="PLC 通讯配置文件路径",
    )
    parser.add_argument(
        "--photo-mode",
        "--start-photo-mode",
        dest="start_photo_mode",
        action="store_true",
        help="启动后冻结首帧并识别苹果",
    )
    parser.add_argument(
        "--photo-dir",
        type=Path,
        default=DEFAULT_PHOTO_DIR,
        help="拍照模式保存原始图片的目录",
    )
    parser.add_argument(
        "--check-camera",
        action="store_true",
        help="只检查摄像头，不启动检测窗口",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    plc_publisher = PlcPublisher(load_plc_config(args.plc_config))
    photo_mode = PhotoCaptureMode(args.photo_dir)
    if args.start_photo_mode:
        photo_mode.enter()
    camera_names = args.camera_name or DEFAULT_CAMERA_NAMES
    # Laptop front cameras are normally index 0 or 1. Put likely RealSense
    # UVC indices later so the front-camera switch does not prefer the depth
    # camera's optional OpenCV video interface.
    front_indices = (
        [args.camera_index]
        if args.camera_index is not None
        else [0, 1, 3, 4, 5, 2]
    )

    camera = None
    camera_description = ""
    if args.camera_source == "front":
        camera, camera_description = open_with_opencv(
            front_indices,
            args.width,
            args.height,
            args.fps,
        )
    elif args.camera_source == "realsense":
        camera, camera_description = open_with_realsense(
            args.width,
            args.height,
            args.fps,
        )
    elif args.camera_index is not None:
        camera, camera_description = open_with_opencv(
            front_indices,
            args.width,
            args.height,
            args.fps,
        )
    else:
        if args.camera_name is None:
            camera, camera_description = open_with_realsense(
                args.width,
                args.height,
                args.fps,
            )
        if camera is None:
            camera, camera_description = open_with_ffmpeg(
                camera_names,
                args.width,
                args.height,
                args.fps,
            )
        if camera is None:
            camera, camera_description = open_with_opencv(
                front_indices,
                args.width,
                args.height,
                args.fps,
            )

    if camera is None:
        if args.camera_source == "front":
            print("错误：没有打开电脑前置摄像头。")
            print("请关闭占用摄像头的程序，或用 --camera-index 指定编号。")
        elif args.camera_source == "realsense":
            print("错误：没有打开 RealSense 双目相机。")
            print("请检查 USB 3.0 连接、RealSense 驱动和相机占用情况。")
        else:
            print("错误：没有可用摄像头。")
            print(
                "请确认 RealSense 双目相机已连接，"
                "或先用 Windows 相机应用测试电脑摄像头。"
            )
        print("连接后可用 --check-camera 先检查画面。")
        return 2

    print(f"摄像头已打开：{camera_description}")
    print("运行中按 C 可在 RealSense 双目相机和电脑前置摄像头之间切换。")
    depth_enabled = isinstance(camera, RealSenseCamera)
    if depth_enabled:
        intrinsics = camera.intrinsics
        if intrinsics is None:
            print("三维坐标：不可用（未读取到彩色相机内参）")
            depth_enabled = False
        else:
            print(
                "三维坐标：开启（相机坐标系，X→右，Y→上，Z→前，单位：米）"
            )
            print(
                "彩色相机内参："
                f"fx={intrinsics.fx:.3f}, fy={intrinsics.fy:.3f}, "
                f"cx={intrinsics.ppx:.3f}, cy={intrinsics.ppy:.3f}"
            )
    else:
        print("三维坐标：不可用（当前摄像头没有深度流）")
    actual_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = camera.get(cv2.CAP_PROP_FPS)
    print(f"画面：{actual_width}x{actual_height} @ {actual_fps:.0f} FPS")

    if args.check_camera:
        ok, frame = camera.read()
        camera.release()
        if not ok or frame is None:
            print("错误：摄像头已打开，但没有读到画面。")
            return 3
        print(f"摄像头检查成功，画面尺寸：{frame.shape[1]}x{frame.shape[0]}")
        return 0

    model_path = args.model.resolve()
    if not model_path.exists():
        camera.release()
        print(f"错误：模型不存在：{model_path}")
        return 4

    print(f"加载模型：{model_path}")
    model = YOLO(str(model_path))
    names = "apple"
    class_names = (
        names
        if isinstance(names, dict)
        else {index: name for index, name in enumerate(names)}
    )
    colors = {
        0: (0, 255, 0),
        1: (0, 0, 255),
    }

    # OpenCV Win32 HighGUI can create an extra black window for non-ASCII
    # titles, so keep the native title ASCII. Chinese UI text is drawn in-frame.
    window_name = "FruitRealtimeStereo"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, actual_width, actual_height)
    small_width, small_height = fit_small_window(
        actual_width,
        actual_height,
        args.small_width,
    )
    initial_fullscreen_pending = (
        not args.no_fullscreen and not args.small_window
    )
    initial_small_pending = args.small_window
    initial_mode_pending = True
    fullscreen_active = False
    small_active = False
    source_notice = ""
    source_notice_until = 0.0
    frozen_frame: np.ndarray | None = None
    frozen_depth: np.ndarray | None = None
    frozen_detection: FrozenDetectionResult | None = None
    pending_freeze_command_id: int | None = (
        0 if photo_mode.active else None
    )
    if photo_mode.active:
        plc_publisher.set_control_status(
            state=PlcControlState.FROZEN_PROCESSING,
            command_id=0,
            result=PlcCommandResult.ACCEPTED,
            photo_saved=False,
            error_code=PlcControlError.NONE,
        )
    print(
        "拍照识别：P 冻结当前画面并识别苹果，再按 P 恢复实时画面；"
        f"S/空格保存原始图片到 {photo_mode.output_dir}"
    )
    if photo_mode.active:
        print("拍照识别已开启，将冻结首帧并识别苹果。")
    print("开始检测，Esc 或 Q 退出。")

    last_time = time.time()
    fps_smooth = 0.0
    try:
        plc_publisher.start()
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("摄像头画面中断。")
                break

            for control_command in plc_publisher.poll_control_commands():
                command_id = control_command.command_id
                try:
                    command_code = PlcControlCommandCode(
                        control_command.command
                    )
                except (TypeError, ValueError):
                    current = plc_publisher.control_status()
                    plc_publisher.set_control_status(
                        state=current.state,
                        command_id=command_id,
                        result=PlcCommandResult.REJECTED,
                        error_code=PlcControlError.UNSUPPORTED_COMMAND,
                    )
                    source_notice = f"PLC 命令不支持：{control_command.command}"
                    source_notice_until = time.time() + 5.0
                    continue

                if command_code == PlcControlCommandCode.FREEZE_CAPTURE:
                    frozen_frame = frame.copy()
                    frozen_depth = (
                        camera.last_depth.copy()
                        if isinstance(camera, RealSenseCamera)
                        and camera.last_depth is not None
                        else None
                    )
                    photo_mode.enter()
                    frozen_detection = None
                    pending_freeze_command_id = command_id
                    plc_publisher.update(0, [])
                    plc_publisher.set_control_status(
                        state=PlcControlState.FROZEN_PROCESSING,
                        command_id=command_id,
                        result=PlcCommandResult.ACCEPTED,
                        photo_saved=False,
                        error_code=PlcControlError.NONE,
                    )
                    source_notice = (
                        f"PLC 已触发冻结识别，命令号 {command_id}"
                    )
                    source_notice_until = time.time() + 3.0
                    print(source_notice)

                elif command_code in (
                    PlcControlCommandCode.RESUME_LIVE,
                    PlcControlCommandCode.CANCEL_FREEZE,
                ):
                    cancelled = (
                        command_code == PlcControlCommandCode.CANCEL_FREEZE
                    )
                    photo_mode.leave()
                    frozen_frame = None
                    frozen_depth = None
                    frozen_detection = None
                    pending_freeze_command_id = None
                    plc_publisher.update(0, [])
                    plc_publisher.set_control_status(
                        state=PlcControlState.LIVE,
                        command_id=command_id,
                        result=(
                            PlcCommandResult.CANCELLED
                            if cancelled
                            else PlcCommandResult.DONE
                        ),
                        photo_saved=False,
                        error_code=PlcControlError.NONE,
                    )
                    source_notice = (
                        "PLC 已取消冻结画面"
                        if cancelled
                        else "PLC 已恢复实时画面"
                    )
                    source_notice_until = time.time() + 3.0
                    print(source_notice)

                elif command_code == PlcControlCommandCode.SAVE_PHOTO:
                    current = plc_publisher.control_status()
                    if not photo_mode.active or frozen_frame is None:
                        plc_publisher.set_control_status(
                            state=current.state,
                            command_id=command_id,
                            result=PlcCommandResult.REJECTED,
                            photo_saved=False,
                            error_code=PlcControlError.NO_FROZEN_FRAME,
                        )
                        source_notice = "PLC 保存失败：当前没有冻结画面"
                    else:
                        try:
                            snapshot_path = photo_mode.save_frame(
                                frozen_frame
                            )
                            plc_publisher.set_control_status(
                                state=current.state,
                                command_id=command_id,
                                result=PlcCommandResult.DONE,
                                photo_saved=True,
                                error_code=PlcControlError.NONE,
                            )
                            source_notice = (
                                f"PLC 已保存照片：{snapshot_path.name}"
                            )
                            print(f"照片已保存：{snapshot_path}")
                        except (OSError, RuntimeError, ValueError) as exc:
                            plc_publisher.set_control_status(
                                state=current.state,
                                command_id=command_id,
                                result=PlcCommandResult.REJECTED,
                                photo_saved=False,
                                error_code=PlcControlError.SAVE_FAILED,
                            )
                            source_notice = f"PLC 保存照片失败：{exc}"
                            print(source_notice)
                    source_notice_until = time.time() + 5.0

                elif command_code == PlcControlCommandCode.NOP:
                    plc_publisher.set_control_status(
                        state=(
                            PlcControlState.FROZEN_PROCESSING
                            if pending_freeze_command_id is not None
                            else (
                                PlcControlState.FROZEN_READY
                                if photo_mode.active
                                else PlcControlState.LIVE
                            )
                        ),
                        command_id=command_id,
                        result=PlcCommandResult.DONE,
                        error_code=PlcControlError.NONE,
                    )

            if photo_mode.active and frozen_frame is None:
                frozen_frame = frame.copy()
                frozen_detection = None
                if isinstance(camera, RealSenseCamera):
                    frozen_depth = (
                        camera.last_depth.copy()
                        if camera.last_depth is not None
                        else None
                    )
            if frozen_frame is not None:
                frame = frozen_frame
                if isinstance(camera, RealSenseCamera):
                    camera.last_depth = frozen_depth

            now = time.time()
            delta = now - last_time
            last_time = now
            if delta > 0:
                fps_smooth = fps_smooth * 0.9 + 0.1 / delta

            texts: list[TextItem] = []
            if photo_mode.active and frozen_detection is not None:
                annotated = frozen_detection.annotated.copy()
                counter = Counter(frozen_detection.counter)
                plc_targets = list(frozen_detection.targets)
                texts.extend(frozen_detection.texts)
            else:
                annotated = frame.copy()
                counter = Counter()
                plc_targets: list[
                    tuple[float, float, float, float]
                ] = []
                result = model(frame, conf=args.conf, verbose=False)[0]
                # 屏幕中心基准0点
                cv2.circle(
                    annotated,
                    (annotated.shape[1] // 2, annotated.shape[0] // 2),
                    5,
                    (0, 0, 255),
                    -1,
                    cv2.LINE_AA,
                )
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    class_name = class_names.get(
                        class_id,
                        f"class_{class_id}",
                    )
                    counter[class_name] += 1
                    confidence = float(box.conf[0])
                    box_color = colors.get(
                        class_id,
                        (255, 255, 255),
                    )
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        box_color,
                        2,
                    )
                    coordinate_text = "XYZ: 无深度数据"
                    if depth_enabled:
                        point = camera.point_at_box((x1, y1, x2, y2))
                        if point is not None:
                            x, y, z = point
                            plc_targets.append((x, y, z, confidence))
                            coordinate_text = (
                                f"X={x:+.3f} Y={y:+.3f} Z={z:.3f} m"
                            )
                            center_u = (x1 + x2) // 2
                            center_v = (y1 + y2) // 2
                            cv2.circle(
                                annotated,
                                (center_u, center_v),
                                4,
                                box_color,
                                -1,
                                cv2.LINE_AA,
                            )
                        else:
                            coordinate_text = "XYZ: 深度不可用"
                    texts.append(
                        (
                            (
                                f"{class_name} {confidence:.2f}"
                                f" | {coordinate_text}"
                            ),
                            (
                                max(
                                    0,
                                    min(x1, annotated.shape[1] - 430),
                                ),
                                max(y1 - 24, 0),
                            ),
                            box_color,
                            18,
                        )
                    )
                if photo_mode.active:
                    frozen_detection = FrozenDetectionResult(
                        annotated=annotated.copy(),
                        counter=Counter(counter),
                        targets=tuple(plc_targets),
                        texts=tuple(texts),
                    )

            total = sum(counter.values())
            plc_publisher.update(total, plc_targets)
            if (
                photo_mode.active
                and pending_freeze_command_id is not None
            ):
                current = plc_publisher.control_status()
                plc_publisher.set_control_status(
                    state=PlcControlState.FROZEN_READY,
                    command_id=pending_freeze_command_id,
                    result=PlcCommandResult.DONE,
                    photo_saved=current.photo_saved,
                    error_code=PlcControlError.NONE,
                )
                pending_freeze_command_id = None
            if photo_mode.active:
                texts.append(
                    (
                        (
                            f"拍照识别 | {total} 个苹果"
                            f" | XYZ {len(plc_targets)} 个"
                            f" | 已保存 {photo_mode.saved_count} 张"
                        ),
                        (10, 8),
                        (0, 220, 255),
                        21,
                    )
                )
            else:
                texts.append(
                    (
                        (
                            f"检测 {total} 个 | XYZ {len(plc_targets)} 个"
                            f" | {fps_smooth:.0f} FPS"
                        ),
                        (10, 8),
                        (0, 255, 0),
                        21,
                    )
                )
            for row, (name, count) in enumerate(counter.items()):
                texts.append(
                    (
                        f"{name} x{count}",
                        (10, 40 + row * 28),
                        (0, 255, 255),
                        19,
                    )
                )
            camera_source_text = (
                "摄像头：RealSense 双目（XYZ 可用）"
                if depth_enabled
                else "摄像头：电脑前置/USB 摄像头（无深度）"
            )
            texts.append(
                (
                    camera_source_text,
                    (10, annotated.shape[0] - 86),
                    (120, 220, 255),
                    17,
                )
            )
            if source_notice and now < source_notice_until:
                texts.append(
                    (
                        source_notice,
                        (10, 76),
                        (0, 180, 255),
                        18,
                    )
                )
            if photo_mode.active:
                coordinate_hint = "画面已冻结，正在识别这张照片中的苹果"
            elif depth_enabled:
                coordinate_hint = "相机坐标 XYZ (m)：X→右  Y→上  Z→前"
            else:
                coordinate_hint = "当前摄像头无深度，无法计算 XYZ"
            texts.append(
                (
                    coordinate_hint,
                    (10, annotated.shape[0] - 30),
                    (255, 200, 80),
                    17,
                )
            )
            if fullscreen_active:
                window_mode = "全屏"
            elif small_active:
                window_mode = "小窗"
            else:
                window_mode = "普通窗口"
            photo_hint = (
                "S/空格 保存  P 恢复实时"
                if photo_mode.active
                else "P 冻结画面并识别"
            )
            texts.append(
                (
                    (
                        f"{window_mode} | C 切换摄像头  F11 全屏  "
                        f"F10 小窗 | {photo_hint} | Esc/Q 退出"
                    ),
                    (10, annotated.shape[0] - 58),
                    (230, 230, 230),
                    17,
                )
            )
            annotated = draw_texts(annotated, texts)
            cv2.imshow(window_name, annotated)
            if initial_mode_pending:
                # HighGUI's Win32 fullscreen backend can produce a black window.
                # Prefer resizing the real window after its first frame is shown.
                cv2.waitKey(1)
                if initial_fullscreen_pending:
                    if set_windows_fullscreen(window_name) is None:
                        cv2.setWindowProperty(
                            window_name,
                            cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_FULLSCREEN,
                        )
                    fullscreen_active = True
                elif initial_small_pending:
                    if (
                        set_windows_windowed(
                            window_name,
                            small_width,
                            small_height,
                        )
                        is None
                    ):
                        cv2.setWindowProperty(
                            window_name,
                            cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_NORMAL,
                        )
                        cv2.resizeWindow(
                            window_name,
                            small_width,
                            small_height,
                        )
                    small_active = True
                initial_mode_pending = False

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break

            if key in (ord("p"), ord("P")):
                entering_photo_mode = not photo_mode.active
                frozen_frame = frame.copy() if entering_photo_mode else None
                frozen_detection = None
                frozen_depth = (
                    camera.last_depth.copy()
                    if entering_photo_mode
                    and isinstance(camera, RealSenseCamera)
                    and camera.last_depth is not None
                    else None
                )
                photo_mode.set_active(entering_photo_mode)
                plc_publisher.update(0, [])
                pending_freeze_command_id = (
                    0 if entering_photo_mode else None
                )
                plc_publisher.set_control_status(
                    state=(
                        PlcControlState.FROZEN_PROCESSING
                        if entering_photo_mode
                        else PlcControlState.LIVE
                    ),
                    command_id=0,
                    result=(
                        PlcCommandResult.ACCEPTED
                        if entering_photo_mode
                        else PlcCommandResult.NONE
                    ),
                    photo_saved=False,
                    error_code=PlcControlError.NONE,
                )
                source_notice = (
                    "画面已冻结，正在识别苹果数据"
                    if entering_photo_mode
                    else "已恢复实时画面"
                )
                source_notice_until = time.time() + 3.0

            if (
                photo_mode.active
                and key in (ord("s"), ord("S"), ord(" "))
            ):
                current = plc_publisher.control_status()
                try:
                    snapshot_path = photo_mode.save_frame(frame)
                    plc_publisher.set_control_status(
                        state=current.state,
                        command_id=current.command_id,
                        result=PlcCommandResult.DONE,
                        photo_saved=True,
                        error_code=PlcControlError.NONE,
                    )
                    source_notice = f"照片已保存：{snapshot_path.name}"
                    source_notice_until = time.time() + 3.0
                    print(f"照片已保存：{snapshot_path}")
                except (OSError, RuntimeError, ValueError) as exc:
                    plc_publisher.set_control_status(
                        state=current.state,
                        command_id=current.command_id,
                        result=PlcCommandResult.REJECTED,
                        photo_saved=False,
                        error_code=PlcControlError.SAVE_FAILED,
                    )
                    source_notice = f"照片保存失败：{exc}"
                    source_notice_until = time.time() + 5.0
                    print(f"照片保存失败：{exc}")

            if key in (ord("c"), ord("C")):
                was_depth_camera = depth_enabled
                was_ffmpeg_camera = isinstance(camera, FFmpegCamera)
                # Clear the last XYZ while camera hardware is being reopened
                # so the PLC cannot keep consuming stale coordinates.
                plc_publisher.update(0, [])
                camera.release()

                replacement = None
                replacement_description = ""
                if not was_depth_camera:
                    replacement, replacement_description = (
                        open_with_realsense(
                            args.width,
                            args.height,
                            args.fps,
                        )
                    )
                else:
                    replacement, replacement_description = (
                        open_with_opencv(
                            front_indices,
                            args.width,
                            args.height,
                            args.fps,
                        )
                    )

                if replacement is not None:
                    camera = replacement
                    camera_description = replacement_description
                    source_notice = f"摄像头已切换：{camera_description}"
                else:
                    if was_depth_camera:
                        camera, camera_description = open_with_realsense(
                            args.width,
                            args.height,
                            args.fps,
                        )
                    elif was_ffmpeg_camera:
                        camera, camera_description = open_with_ffmpeg(
                            camera_names,
                            args.width,
                            args.height,
                            args.fps,
                        )
                    else:
                        camera, camera_description = open_with_opencv(
                            front_indices,
                            args.width,
                            args.height,
                            args.fps,
                        )
                    source_notice = (
                        "目标摄像头不可用，已保留原摄像头"
                        if camera is not None
                        else "摄像头切换失败"
                    )

                source_notice_until = time.time() + 3.0
                if camera is None:
                    print("错误：摄像头切换失败，无法重新打开原摄像头。")
                    break

                if photo_mode.active:
                    frozen_frame = None
                    frozen_depth = None
                    frozen_detection = None
                    pending_freeze_command_id = 0
                    plc_publisher.set_control_status(
                        state=PlcControlState.FROZEN_PROCESSING,
                        command_id=0,
                        result=PlcCommandResult.ACCEPTED,
                        photo_saved=False,
                        error_code=PlcControlError.NONE,
                    )
                depth_enabled = isinstance(camera, RealSenseCamera)
                intrinsics = camera.intrinsics if depth_enabled else None
                if depth_enabled and intrinsics is None:
                    depth_enabled = False
                actual_width = int(
                    camera.get(cv2.CAP_PROP_FRAME_WIDTH)
                ) or args.width
                actual_height = int(
                    camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
                ) or args.height
                actual_fps = camera.get(cv2.CAP_PROP_FPS)
                small_width, small_height = fit_small_window(
                    actual_width,
                    actual_height,
                    args.small_width,
                )
                if small_active:
                    cv2.resizeWindow(
                        window_name,
                        small_width,
                        small_height,
                    )
                elif not fullscreen_active:
                    cv2.resizeWindow(
                        window_name,
                        actual_width,
                        actual_height,
                    )
                print(
                    f"当前摄像头：{camera_description}，"
                    f"深度={'可用' if depth_enabled else '不可用'}"
                )

            toggle_fullscreen = windows_shortcut_pressed_once(
                window_name,
                0x7A,  # VK_F11
            )
            if key in (ord("f"), ord("F")):
                toggle_fullscreen = True

            if toggle_fullscreen:
                if fullscreen_active:
                    fullscreen_active = False
                    target_width = small_width if small_active else actual_width
                    target_height = (
                        small_height if small_active else actual_height
                    )
                    if (
                        set_windows_windowed(
                            window_name,
                            target_width,
                            target_height,
                        )
                        is None
                    ):
                        cv2.setWindowProperty(
                            window_name,
                            cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_NORMAL,
                        )
                        cv2.resizeWindow(
                            window_name,
                            target_width,
                            target_height,
                        )
                else:
                    if set_windows_fullscreen(window_name) is None:
                        cv2.setWindowProperty(
                            window_name,
                            cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_FULLSCREEN,
                        )
                    fullscreen_active = True
            else:
                toggle_small = windows_shortcut_pressed_once(
                    window_name,
                    0x79,  # VK_F10
                )
                if key in (ord("m"), ord("M")):
                    toggle_small = True

                if toggle_small:
                    if fullscreen_active:
                        fullscreen_active = False
                        small_active = True
                    else:
                        small_active = not small_active

                    target_width = small_width if small_active else actual_width
                    target_height = small_height if small_active else actual_height
                    if (
                        set_windows_windowed(
                            window_name,
                            target_width,
                            target_height,
                        )
                        is None
                    ):
                        cv2.setWindowProperty(
                            window_name,
                            cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_NORMAL,
                        )
                        cv2.resizeWindow(
                            window_name,
                            target_width,
                            target_height,
                        )
    except KeyboardInterrupt:
        pass
    finally:
        photo_mode.leave()
        plc_publisher.stop()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
        restore_console_window()
        print("已退出实时检测。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
