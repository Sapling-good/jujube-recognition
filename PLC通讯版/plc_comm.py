from __future__ import annotations

import json
import logging
import math
import queue
import select
import socket
import struct
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any


# Modbus 功能码 16（0x10）：一次写入多个保持寄存器。
MODBUS_WRITE_MULTIPLE_REGISTERS = 0x10

# 第一块是 1 个 16 位苹果数量，末尾保留 3 个通讯状态字。
PAYLOAD_FIXED_WORDS = 4
# 每个苹果固定占 6 个 16 位字：X、Y、Z 各一个 IEEE-754 Real32。
# Each XYZ coordinate is sent as one big-endian Real32 (2 words).
PAYLOAD_WORDS_PER_TARGET = 6
PAYLOAD_MAX_REGISTERS = 123
SIMPLE_STATUS_OFFLINE = 0
SIMPLE_STATUS_LIVE = 1
SIMPLE_STATUS_FROZEN_PROCESSING = 2
SIMPLE_STATUS_FROZEN_READY = 3
SIMPLE_STATUS_FAULT = 4

# 通讯帧固定顺序：数量 -> 苹果 XYZ -> 坐标数/序号/在线。
PAYLOAD_INDEX_FRUIT_COUNT = 0
PAYLOAD_INDEX_TARGET_START = 1

# 拍照模式独立于 PLC 发送。相机由主程序持续读取，本类只负责保存原始画面。
DEFAULT_PHOTO_DIR = Path(__file__).resolve().parent / "拍照"

# 每个目标的数据含义：(X米, Y米, Z米, 置信度0~1)。
XYZTarget = tuple[float, float, float, float]

# 开放式用户通信双向控制协议。
OUC_PROTOCOL_VERSION = 1
OUC_CONTROL_WORDS = 12
OUC_COMMAND_MAGIC = b"\xA5\x5A"
OUC_COMMAND_BYTES = 16
OUC_COMMAND_BODY_STRUCT = struct.Struct(">2sBBIHHH")
OUC_COMMAND_STRUCT = struct.Struct(">2sBBIHHHH")


class PlcControlCommandCode(IntEnum):
    """PLC -> Python command codes carried in the 16-byte OUC command."""

    NOP = 0
    FREEZE_CAPTURE = 1
    RESUME_LIVE = 2
    SAVE_PHOTO = 3
    CANCEL_FREEZE = 4


class PlcControlState(IntEnum):
    """Current Python-side control state returned to the PLC."""

    LIVE = 0
    FROZEN_PROCESSING = 1
    FROZEN_READY = 2
    FAULT = 3


class PlcCommandResult(IntEnum):
    """Acknowledgement result for the most recently handled command."""

    NONE = 0
    ACCEPTED = 1
    DONE = 2
    REJECTED = 3
    CANCELLED = 4


class PlcControlError(IntEnum):
    """Application or framing error reported together with the command result."""

    NONE = 0
    INVALID_COMMAND_FRAME = 1
    UNSUPPORTED_VERSION = 2
    UNSUPPORTED_COMMAND = 3
    NO_FROZEN_FRAME = 4
    SAVE_FAILED = 5
    INTERNAL_ERROR = 6


@dataclass(frozen=True)
class PlcControlCommand:
    command: PlcControlCommandCode | int
    command_id: int
    flags: int = 0
    payload: int = 0
    version: int = OUC_PROTOCOL_VERSION


@dataclass(frozen=True)
class PlcControlStatus:
    state: int = int(PlcControlState.LIVE)
    command_id: int = 0
    result: int = int(PlcCommandResult.NONE)
    photo_saved: bool = False
    error_code: int = int(PlcControlError.NONE)
    flags: int = 0


def payload_word_count(max_targets: int) -> int:
    """Return the fixed frame size in 16-bit words."""
    return PAYLOAD_FIXED_WORDS + PAYLOAD_WORDS_PER_TARGET * max_targets


def _plc_coordinates_mm(
    x_m: float,
    y_m: float,
    z_m: float,
) -> tuple[float, float, float]:
    """Convert the camera's already Y-up coordinates from meters to millimeters."""
    return (
        float(x_m) * 1000.0,
        float(y_m) * 1000.0,
        float(z_m) * 1000.0,
    )


def simple_ouc_word_count(max_targets: int) -> int:
    """Return the OUC frame size with 8 x Real32 XYZ = 104 bytes."""
    return PAYLOAD_FIXED_WORDS + PAYLOAD_WORDS_PER_TARGET * max_targets


def crc16_ccitt(data: bytes, initial: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE: poly=0x1021, init=0xFFFF, no final XOR."""
    crc = initial & 0xFFFF
    for value in data:
        crc ^= value << 8
        for _ in range(8):
            crc = (
                ((crc << 1) ^ 0x1021) & 0xFFFF
                if crc & 0x8000
                else (crc << 1) & 0xFFFF
            )
    return crc


def encode_ouc_command(
    command: PlcControlCommandCode | int,
    command_id: int,
    *,
    flags: int = 0,
    payload: int = 0,
) -> bytes:
    """Build the fixed 16-byte PLC -> Python command frame."""
    body = OUC_COMMAND_BODY_STRUCT.pack(
        OUC_COMMAND_MAGIC,
        OUC_PROTOCOL_VERSION,
        int(command) & 0xFF,
        int(command_id) & 0xFFFFFFFF,
        int(flags) & 0xFFFF,
        int(payload) & 0xFFFF,
        0,
    )
    return body + struct.pack(">H", crc16_ccitt(body))


class _OucCommandParser:
    """Incrementally parse fixed command frames from the TCP byte stream."""

    def __init__(self) -> None:
        self.buffer = bytearray()

    def reset(self) -> None:
        self.buffer.clear()

    def feed(
        self,
        data: bytes,
    ) -> tuple[
        list[PlcControlCommand],
        list[tuple[PlcControlError, str]],
    ]:
        commands: list[PlcControlCommand] = []
        errors: list[tuple[PlcControlError, str]] = []
        self.buffer.extend(data)

        while True:
            magic_index = self.buffer.find(OUC_COMMAND_MAGIC)
            if magic_index < 0:
                if len(self.buffer) > len(OUC_COMMAND_MAGIC) - 1:
                    del self.buffer[:-1]
                    errors.append(
                        (
                            PlcControlError.INVALID_COMMAND_FRAME,
                            "命令流中未找到帧头",
                        )
                    )
                break
            if magic_index > 0:
                del self.buffer[:magic_index]
                errors.append(
                    (
                        PlcControlError.INVALID_COMMAND_FRAME,
                        "已丢弃帧头前的无效字节",
                    )
                )
            if len(self.buffer) < OUC_COMMAND_BYTES:
                break

            raw = bytes(self.buffer[:OUC_COMMAND_BYTES])
            del self.buffer[:OUC_COMMAND_BYTES]
            (
                magic,
                version,
                command_value,
                command_id,
                flags,
                payload,
                _reserved,
                received_crc,
            ) = OUC_COMMAND_STRUCT.unpack(raw)
            expected_crc = crc16_ccitt(raw[:-2])
            if magic != OUC_COMMAND_MAGIC or received_crc != expected_crc:
                errors.append(
                    (
                        PlcControlError.INVALID_COMMAND_FRAME,
                        "命令帧 CRC 或帧头错误",
                    )
                )
                continue
            if version != OUC_PROTOCOL_VERSION:
                errors.append(
                    (
                        PlcControlError.UNSUPPORTED_VERSION,
                        f"不支持的命令协议版本：{version}",
                    )
                )
                continue

            try:
                command: PlcControlCommandCode | int = (
                    PlcControlCommandCode(command_value)
                )
            except ValueError:
                command = command_value
            commands.append(
                PlcControlCommand(
                    command=command,
                    command_id=command_id,
                    flags=flags,
                    payload=payload,
                    version=version,
                )
            )
        return commands, errors


class _IntControlParser:
    """Parse the PLC control as one big-endian signed Int (2 bytes)."""

    def __init__(self) -> None:
        self.buffer = bytearray()

    def reset(self) -> None:
        self.buffer.clear()

    def feed(
        self,
        data: bytes,
    ) -> tuple[list[int], list[tuple[PlcControlError, str]]]:
        values: list[int] = []
        invalid_count = 0
        self.buffer.extend(data)

        while len(self.buffer) >= 2:
            value = struct.unpack(">h", self.buffer[:2])[0]
            del self.buffer[:2]
            if value in (0, 1):
                values.append(value)
            else:
                invalid_count += 1

        errors = (
            [
                (
                    PlcControlError.INVALID_COMMAND_FRAME,
                    f"已忽略 {invalid_count} 个无效控制值",
                )
            ]
            if invalid_count
            else []
        )
        return values, errors


@dataclass(frozen=True)
class PlcConfig:
    # 以下配置只决定“往哪里发、用什么协议发”，不作为业务数据写入 PLC。
    # enabled：Python 本地开关；False 时不启动 PLC 发送线程。true
    enabled: bool = False
    # protocol：tcp_ouc、modbus_tcp 或 s7。
    protocol: str = "tcp_ouc"
    # ip：PLC 的 IPv4 地址。
    ip: str = "192.168.8.8"
    # local_ip：相机电脑用于连接 PLC 的本机网卡地址；空字符串表示自动选择。
    local_ip: str = "192.168.8.10"
    # port：开放式用户通信默认 2000；Modbus TCP 为 502；S7 为 102。
    port: int = 2000
    # unit_id：Modbus 从站/单元号，常用 1。
    unit_id: int = 1
    # register_address：完整 XYZ 帧在 Modbus 保持寄存器中的起始地址。
    register_address: int = 0
    # db_number：S7 模式写入的数据块号，例如 DB1。
    db_number: int = 1
    # db_start：S7 数据块内起始字节偏移，例如 0 表示 DBW0。
    db_start: int = 0
    # rack/slot：S7 PLC 的机架号和槽号，S7-1200 常见 0/1。
    rack: int = 0
    slot: int = 1
    # send_interval_sec：后台发送周期，默认每 0.2 秒刷新一次 PLC 数据。
    send_interval_sec: float = 0.2
    # timeout_sec：TCP 连接和收发超时时间。
    timeout_sec: float = 0.5
    # control_enabled：启用 Int 两字节控制；0=实时，1=冻结识别。
    control_enabled: bool = False
    # max_targets：每帧最多发送多少个果实的 XYZ 坐标，默认最近 8 个。
    max_targets: int = 8
    # log_file：Python 本地通讯日志路径，不发送给 PLC。
    log_file: Path = Path("plc_comm.log")


def build_payload(
    fruit_count: int,
    sequence: int,
    online: int,
    targets: list[XYZTarget] | tuple[XYZTarget, ...],
    max_targets: int,
) -> list[int]:
    """Build FruitCount, fixed XYZ slots, then communication trailer."""
    if max_targets < 1:
        raise ValueError("max_targets 必须大于 0")

    ordered = sorted(targets, key=lambda target: float(target[2]))
    selected = ordered[:max_targets]
    values = [max(0, min(0xFFFF, int(fruit_count)))]

    for index in range(max_targets):
        if index >= len(selected):
            values.extend([0] * PAYLOAD_WORDS_PER_TARGET)
            continue

        x_m, y_m, z_m, _confidence = selected[index]
        coordinate_mm = _plc_coordinates_mm(x_m, y_m, z_m)
        for value in coordinate_mm:
            values.extend(struct.unpack(">HH", struct.pack(">f", value)))

    values.extend(
        [
            len(selected),
            int(sequence) & 0xFFFF,
            1 if int(online) else 0,
        ]
    )
    return values


def build_ouc_payload(
    fruit_count: int,
    sequence: int,
    online: int,
    targets: list[XYZTarget] | tuple[XYZTarget, ...],
    max_targets: int,
    control_status: PlcControlStatus,
) -> list[int]:
    """Build the OUC data frame with control status and a trailing CRC word."""
    values = build_payload(
        fruit_count,
        sequence,
        online,
        targets,
        max_targets,
    )
    command_id = int(control_status.command_id) & 0xFFFFFFFF
    values.extend(
        [
            OUC_PROTOCOL_VERSION,
            int(control_status.state) & 0xFFFF,
            (command_id >> 16) & 0xFFFF,
            command_id & 0xFFFF,
            int(control_status.result) & 0xFFFF,
            1 if control_status.photo_saved else 0,
            int(control_status.error_code) & 0xFFFF,
            int(control_status.flags) & 0xFFFF,
            0,
            0,
            0,
        ]
    )
    values.append(crc16_ccitt(struct.pack(f">{len(values)}H", *values)))
    return values


def build_simple_ouc_payload(
    fruit_count: int,
    sequence: int,
    camera_status: int,
    targets: list[XYZTarget] | tuple[XYZTarget, ...],
    max_targets: int,
) -> list[int]:
    """Build a 104-byte PLC frame with fixed Real32 XYZ slots in millimeters."""
    if max_targets < 1:
        raise ValueError("max_targets 必须大于 0")

    ordered = sorted(targets, key=lambda target: float(target[2]))
    selected = ordered[:max_targets]
    values = [max(0, min(0xFFFF, int(fruit_count)))]
    for index in range(max_targets):
        if index >= len(selected):
            values.extend([0] * PAYLOAD_WORDS_PER_TARGET)
            continue
        x_m, y_m, z_m, _confidence = selected[index]
        for value in _plc_coordinates_mm(x_m, y_m, z_m):
            coordinate_mm = round(float(value), 3)
            values.extend(
                struct.unpack(">HH", struct.pack(">f", coordinate_mm))
            )
    values.extend(
        [
            len(selected),
            int(sequence) & 0xFFFF,
            max(0, min(0xFFFF, int(camera_status))),
        ]
    )
    return values


def _bounded_int(
    data: dict[str, Any],
    key: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    try:
        value = int(data.get(key, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 必须是整数") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{key} 必须在 {minimum} 到 {maximum} 之间")
    return value


def _positive_float(
    data: dict[str, Any],
    key: str,
    default: float,
    minimum: float,
) -> float:
    try:
        value = float(data.get(key, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 必须是数字") from exc
    if value < minimum:
        raise ValueError(f"{key} 不能小于 {minimum}")
    return value


class PhotoCaptureMode:
    """Save unannotated camera frames as JPEG files while photo mode is active."""

    def __init__(
        self,
        output_dir: Path = DEFAULT_PHOTO_DIR,
        *,
        jpeg_quality: int = 95,
        filename_prefix: str = "photo",
    ) -> None:
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("JPEG 质量必须在 1 到 100 之间")
        prefix = filename_prefix.strip() or "photo"
        if any(char in prefix for char in '<>:"/\\|?*'):
            raise ValueError("拍照文件名前缀不能包含路径或非法字符")

        self.output_dir = output_dir.expanduser()
        self.jpeg_quality = jpeg_quality
        self.filename_prefix = prefix
        self._active = False
        self._saved_count = 0
        self._last_path: Path | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._active

    @property
    def saved_count(self) -> int:
        with self._lock:
            return self._saved_count

    @property
    def last_path(self) -> Path | None:
        with self._lock:
            return self._last_path

    def enter(self) -> None:
        self._active = True

    def leave(self) -> None:
        self._active = False

    def set_active(self, active: bool) -> None:
        self._active = bool(active)

    def save_frame(self, frame: Any) -> Path:
        """Encode and save one raw frame; overlays must not be applied first."""
        if not self._active:
            raise RuntimeError("拍照模式未开启")
        if frame is None or not hasattr(frame, "shape"):
            raise ValueError("没有可保存的相机画面")
        if len(frame.shape) < 2:
            raise ValueError("相机画面尺寸无效")

        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("保存照片需要安装 opencv-python") from exc

        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            next_number = self._saved_count + 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = (
            f"{self.filename_prefix}_{timestamp}_{next_number:04d}.jpg"
        )
        path = self.output_dir / filename

        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not ok:
            raise OSError("相机画面 JPEG 编码失败")
        path.write_bytes(encoded.tobytes())

        with self._lock:
            self._saved_count += 1
            self._last_path = path
        return path


def load_plc_config(path: Path) -> PlcConfig:
    """Load and validate PLC settings; invalid settings safely disable PLC I/O."""
    config_path = path.expanduser().resolve()
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError("配置文件顶层必须是 JSON 对象")

        protocol = str(raw.get("protocol", "tcp_ouc")).strip().lower()
        if protocol in {"modbus", "modbus-tcp"}:
            protocol = "modbus_tcp"
        if protocol in {
            "ouc",
            "open-user-tcp",
            "open_user_communication",
            "open_user_tcp",
        }:
            protocol = "tcp_ouc"
        if protocol not in {"tcp_ouc", "modbus_tcp", "s7"}:
            raise ValueError(
                "protocol 只能是 tcp_ouc、modbus_tcp 或 s7"
            )

        default_port = {"tcp_ouc": 2000, "s7": 102}.get(
            protocol,
            502,
        )
        log_name = str(raw.get("log_file", "plc_comm.log")).strip()
        log_file = Path(log_name)
        if not log_file.is_absolute():
            log_file = config_path.parent / log_file
        max_targets_limit = (
            PAYLOAD_MAX_REGISTERS - PAYLOAD_FIXED_WORDS
        ) // PAYLOAD_WORDS_PER_TARGET
        max_targets = _bounded_int(
            raw,
            "max_targets",
            8,
            1,
            max_targets_limit,
        )
        payload_registers = payload_word_count(max_targets)
        if payload_registers > PAYLOAD_MAX_REGISTERS:
            raise ValueError("max_targets 使 Modbus 写入超过 123 个寄存器")
        max_register_address = 65535 - (payload_registers - 1)
        max_db_start = 65535 - (payload_registers * 2 - 1)

        return PlcConfig(
            enabled=bool(raw.get("enabled", False)),
            protocol=protocol,
            ip=str(raw.get("ip", "192.168.8.8")).strip(),
            local_ip=str(raw.get("local_ip", "")).strip(),
            port=_bounded_int(raw, "port", default_port, 1, 65535),
            unit_id=_bounded_int(raw, "unit_id", 1, 0, 255),
            register_address=_bounded_int(
                raw,
                "register_address",
                0,
                0,
                max_register_address,
            ),
            db_number=_bounded_int(raw, "db_number", 1, 1, 65535),
            db_start=_bounded_int(raw, "db_start", 0, 0, max_db_start),
            rack=_bounded_int(raw, "rack", 0, 0, 7),
            slot=_bounded_int(raw, "slot", 1, 0, 31),
            send_interval_sec=_positive_float(
                raw,
                "send_interval_sec",
                0.2,
                0.05,
            ),
            timeout_sec=_positive_float(raw, "timeout_sec", 0.5, 0.1),
            control_enabled=bool(raw.get("control_enabled", False)),
            max_targets=max_targets,
            log_file=log_file.resolve(),
        )
    except Exception as exc:
        fallback = PlcConfig(enabled=False)
        try:
            _configure_logger(fallback.log_file.resolve())
        except OSError:
            _configure_logger(Path("plc_comm.log").resolve())
        logging.getLogger("fruit_plc").error(
            "PLC 配置读取失败，已禁用 PLC 通讯：%s（%s）",
            exc,
            config_path,
        )
        return fallback


def _configure_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("fruit_plc")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )
    candidates = [
        log_file,
        Path(tempfile.gettempdir()) / "fruit_plc.log",
    ]
    file_errors: list[OSError] = []
    for candidate in candidates:
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                candidate,
                maxBytes=1_000_000,
                backupCount=2,
                encoding="utf-8",
            )
        except OSError as exc:
            file_errors.append(exc)
            continue
        handler.setFormatter(
            formatter
        )
        logger.addHandler(handler)
        if candidate != log_file:
            logger.warning(
                "PLC 日志文件不可写，已改用临时日志：%s（%s）",
                candidate,
                file_errors[-1] if file_errors else "未知错误",
            )
        return logger

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.warning(
        "PLC 日志文件不可写，已改用控制台输出：%s（%s）",
        log_file,
        file_errors[-1] if file_errors else "未知错误",
    )
    return logger


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = sock.recv(size - len(chunks))
        if not chunk:
            raise ConnectionError("PLC 关闭了连接")
        chunks.extend(chunk)
    return bytes(chunks)


class _ModbusTcpSender:
    """Minimal Modbus TCP client for function 0x10 (write multiple registers)."""

    def __init__(self, config: PlcConfig) -> None:
        self.config = config
        self.sock: socket.socket | None = None
        self.transaction_id = 0

    def connect(self) -> None:
        if self.sock is not None:
            return
        self.sock = socket.create_connection(
            (self.config.ip, self.config.port),
            timeout=self.config.timeout_sec,
        )
        self.sock.settimeout(self.config.timeout_sec)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def write(self, values: list[int]) -> None:
        """Send the fixed XYZ frame to PLC over Modbus TCP."""
        if not values or len(values) > 123:
            raise ValueError("一次只能写入 1 到 123 个 Modbus 寄存器")
        if any(not 0 <= value <= 0xFFFF for value in values):
            raise ValueError("Modbus 寄存器值必须在 0 到 65535 之间")
        expected_words = payload_word_count(self.config.max_targets)
        if len(values) != expected_words:
            raise ValueError(
                f"Modbus 坐标帧应为 {expected_words} 个寄存器"
            )

        self.connect()
        assert self.sock is not None

        self.transaction_id = (self.transaction_id + 1) & 0xFFFF
        byte_count = 2 * len(values)
        request = struct.pack(
            ">HHHBBHHB",
            self.transaction_id,                  # Python -> PLC：事务号
            0,                                    # Python -> PLC：Modbus TCP 协议号
            7 + byte_count,                       # Python -> PLC：后续字节数
            self.config.unit_id,                  # Python -> PLC：从站/单元号
            MODBUS_WRITE_MULTIPLE_REGISTERS,       # Python -> PLC：功能码 0x10
            self.config.register_address,          # Python -> PLC：起始寄存器
            len(values),                          # Python -> PLC：寄存器数量
            byte_count,                           # Python -> PLC：数据字节数
        )
        # values[0] 是苹果数量；之后每个苹果依次为 X/Y/Z 毫米。
        request += struct.pack(f">{len(values)}H", *values)
        self.sock.sendall(request)

        # 以下是 PLC -> Python 的写寄存器响应，协议用于确认“收到了”，
        # 不包含新的 PLC 业务变量。
        header = _recv_exact(self.sock, 7)
        transaction_id, protocol_id, length, _unit_id = struct.unpack(
            ">HHHB",
            header,
        )
        if protocol_id != 0 or length < 2 or length > 260:
            raise ConnectionError("收到无效的 Modbus TCP 报文头")
        body = _recv_exact(self.sock, length - 1)

        if transaction_id != self.transaction_id:
            raise ConnectionError("Modbus 事务号不匹配")
        if len(body) < 2:
            raise ConnectionError("Modbus 响应报文过短")
        # body[0]：功能码；body[1]：异常码（功能码带 0x80 时）。
        if body[0] == (MODBUS_WRITE_MULTIPLE_REGISTERS | 0x80):
            raise ConnectionError(f"Modbus 异常响应码：{body[1]}")
        if body[0] != MODBUS_WRITE_MULTIPLE_REGISTERS:
            raise ConnectionError(f"意外的 Modbus 功能码：{body[0]}")
        if len(body) < 5:
            raise ConnectionError("Modbus 写寄存器响应不完整")

        # PLC -> Python：确认写入的起始地址和寄存器数量。
        reply_address, reply_quantity = struct.unpack(">HH", body[1:5])
        if (
            reply_address != self.config.register_address
            or reply_quantity != len(values)
        ):
            raise ConnectionError("Modbus 响应地址或数量与请求不一致")

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None


class _OpenUserTcpSender:
    """Send the application frame over a raw TCP OUC connection."""

    def __init__(self, config: PlcConfig) -> None:
        self.config = config
        self.sock: socket.socket | None = None
        self.control_parser = _IntControlParser()
        self.last_control_value: int | None = None
        self.simple_command_id = 0

    def connect(self) -> None:
        if self.sock is not None:
            return
        sock = socket.create_connection(
            (self.config.ip, self.config.port),
            timeout=self.config.timeout_sec,
            source_address=(
                (self.config.local_ip, 0)
                if self.config.local_ip
                else None
            ),
        )
        try:
            sock.settimeout(self.config.timeout_sec)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except Exception:
            sock.close()
            raise
        self.sock = sock
        self.control_parser.reset()
        self.last_control_value = None

    def write(self, values: list[int]) -> None:
        """Send one fixed-size XYZ frame without a Modbus or S7 header."""
        expected_words = (
            simple_ouc_word_count(self.config.max_targets)
            if self.config.control_enabled
            else payload_word_count(self.config.max_targets)
        )
        if len(values) != expected_words:
            raise ValueError(
                f"开放式用户通信坐标帧应为 {expected_words} 个 16 位数据"
            )
        if any(not 0 <= value <= 0xFFFF for value in values):
            raise ValueError("通讯数据必须在 0 到 65535 之间")

        self.connect()
        assert self.sock is not None
        # TCON+TRCV 按固定长度接收；XYZ 为大端 Real32 毫米。
        self.sock.sendall(struct.pack(f">{len(values)}H", *values))

    def poll_commands(
        self,
    ) -> tuple[list[PlcControlCommand], list[tuple[PlcControlError, str]]]:
        """Read all currently available PLC command bytes without blocking."""
        self.connect()
        assert self.sock is not None
        readable, _, _ = select.select([self.sock], [], [], 0)
        if not readable:
            return [], []

        data = self.sock.recv(4096)
        if not data:
            raise ConnectionError("PLC 关闭了开放式用户通信连接")
        values, errors = self.control_parser.feed(data)
        commands: list[PlcControlCommand] = []
        for value in values:
            if value == self.last_control_value:
                continue
            self.last_control_value = value
            self.simple_command_id = (
                self.simple_command_id + 1
            ) & 0xFFFFFFFF
            if value == int(PlcControlCommandCode.FREEZE_CAPTURE):
                command_code = PlcControlCommandCode.FREEZE_CAPTURE
            elif value == int(PlcControlCommandCode.SAVE_PHOTO):
                command_code = PlcControlCommandCode.SAVE_PHOTO
            elif value in {
                int(PlcControlCommandCode.CANCEL_FREEZE),
                4,
            }:
                command_code = PlcControlCommandCode.CANCEL_FREEZE
            else:
                command_code = PlcControlCommandCode.RESUME_LIVE
            commands.append(
                PlcControlCommand(
                    command=command_code,
                    command_id=self.simple_command_id,
                )
            )
        return commands, errors

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None
                self.control_parser.reset()
                self.last_control_value = None


class _S7Sender:
    """Write the XYZ frame directly into a Siemens data block."""

    def __init__(self, config: PlcConfig) -> None:
        self.config = config
        self.client: Any | None = None

    def connect(self) -> None:
        if self.client is not None and self.client.get_connected():
            return
        try:
            from snap7.client import Client
        except ImportError as exc:
            raise RuntimeError(
                "未安装 python-snap7，请执行 python -m pip install python-snap7"
            ) from exc

        self.close()
        client = Client()
        client.connect(
            self.config.ip,
            self.config.rack,
            self.config.slot,
            self.config.port,
        )
        self.client = client

    def write(self, values: list[int]) -> None:
        """Send the fixed XYZ frame to an S7 data block."""
        expected_words = payload_word_count(self.config.max_targets)
        if len(values) != expected_words:
            raise ValueError(
                f"S7 坐标帧应为 {expected_words} 个 16 位数据"
            )
        self.connect()
        assert self.client is not None
        # 大端 16 位排列，与 DB 中的 UInt/Int/Word 一一对应。
        data = bytearray(struct.pack(f">{len(values)}H", *values))
        self.client.db_write(
            self.config.db_number,
            self.config.db_start,
            data,
        )

    def close(self) -> None:
        if self.client is not None:
            try:
                self.client.disconnect()
            except Exception:
                pass
            self.client = None


class PlcPublisher:
    """Publish the latest detection result without blocking the camera loop."""

    def __init__(self, config: PlcConfig) -> None:
        self.config = config
        self.logger = _configure_logger(config.log_file)
        # Python 内部缓存：(果子总数, 按 Z 从近到远排序的 XYZ 目标)。
        self._latest: tuple[int, tuple[XYZTarget, ...]] | None = None
        self._control_status = PlcControlStatus()
        self._control_commands: queue.Queue[PlcControlCommand] = (
            queue.Queue()
        )
        self._last_received_command_id: int | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.config.enabled:
            self.logger.info("PLC 通讯未启用（enabled=false）")
            return
        if self._thread is not None:
            return

        self._thread = threading.Thread(
            target=self._run,
            name="plc-publisher",
            daemon=True,
        )
        self._thread.start()
        self.logger.info(
            "PLC 发送线程已启动，等待确认连接：%s %s:%s",
            self.config.protocol,
            self.config.ip,
            self.config.port,
        )

    def update(
        self,
        count: int,
        targets: list[XYZTarget] | tuple[XYZTarget, ...],
    ) -> None:
        """Cache current XYZ targets; coordinates are expressed in meters."""
        valid_targets: list[XYZTarget] = []
        for target in targets:
            if len(target) != 4:
                continue
            x_m, y_m, z_m, confidence = map(float, target)
            if not all(math.isfinite(value) for value in (x_m, y_m, z_m)):
                continue
            if z_m <= 0:
                continue
            valid_targets.append((x_m, y_m, z_m, confidence))

        valid_targets.sort(key=lambda target: target[2])
        selected = tuple(valid_targets[: self.config.max_targets])
        with self._lock:
            self._latest = (
                max(0, min(0xFFFF, int(count))),
                selected,
            )

    def control_status(self) -> PlcControlStatus:
        with self._lock:
            return self._control_status

    def set_control_status(
        self,
        *,
        state: PlcControlState | int | None = None,
        command_id: int | None = None,
        result: PlcCommandResult | int | None = None,
        photo_saved: bool | None = None,
        error_code: PlcControlError | int | None = None,
        flags: int | None = None,
    ) -> PlcControlStatus:
        """Atomically update the control fields sent in the next OUC frame."""
        with self._lock:
            previous = self._control_status
            current = PlcControlStatus(
                state=(
                    previous.state
                    if state is None
                    else int(state) & 0xFFFF
                ),
                command_id=(
                    previous.command_id
                    if command_id is None
                    else int(command_id) & 0xFFFFFFFF
                ),
                result=(
                    previous.result
                    if result is None
                    else int(result) & 0xFFFF
                ),
                photo_saved=(
                    previous.photo_saved
                    if photo_saved is None
                    else bool(photo_saved)
                ),
                error_code=(
                    previous.error_code
                    if error_code is None
                    else int(error_code) & 0xFFFF
                ),
                flags=(
                    previous.flags
                    if flags is None
                    else int(flags) & 0xFFFF
                ),
            )
            self._control_status = current
            return current

    def poll_control_commands(self) -> list[PlcControlCommand]:
        """Return all PLC commands received since the previous poll."""
        commands: list[PlcControlCommand] = []
        while True:
            try:
                commands.append(self._control_commands.get_nowait())
            except queue.Empty:
                return commands

    def _accept_control_messages(
        self,
        commands: list[PlcControlCommand],
        errors: list[tuple[PlcControlError, str]],
    ) -> None:
        for error_code, detail in errors:
            self.logger.error("PLC 控制帧错误：%s", detail)
            with self._lock:
                previous = self._control_status
                self._control_status = PlcControlStatus(
                    state=int(PlcControlState.FAULT),
                    command_id=previous.command_id,
                    result=int(PlcCommandResult.REJECTED),
                    photo_saved=previous.photo_saved,
                    error_code=int(error_code),
                    flags=previous.flags,
                )

        for command in commands:
            if command.command_id == self._last_received_command_id:
                continue
            self._last_received_command_id = command.command_id
            self.logger.info(
                "收到 PLC 控制命令：code=%s id=%s flags=%s payload=%s",
                command.command,
                command.command_id,
                command.flags,
                command.payload,
            )
            self._control_commands.put(command)

    def _build_sender_payload(
        self,
        count: int,
        sequence: int,
        online: int,
        targets: tuple[XYZTarget, ...],
        control_status: PlcControlStatus,
    ) -> list[int]:
        if self.config.protocol == "tcp_ouc" and self.config.control_enabled:
            if not online:
                camera_status = SIMPLE_STATUS_OFFLINE
            elif control_status.state == int(PlcControlState.FAULT):
                camera_status = SIMPLE_STATUS_FAULT
            elif control_status.state == int(
                PlcControlState.FROZEN_READY
            ):
                camera_status = SIMPLE_STATUS_FROZEN_READY
            elif control_status.state == int(
                PlcControlState.FROZEN_PROCESSING
            ):
                camera_status = SIMPLE_STATUS_FROZEN_PROCESSING
            else:
                camera_status = SIMPLE_STATUS_LIVE
            return build_simple_ouc_payload(
                count,
                sequence,
                camera_status,
                targets,
                self.config.max_targets,
            )
        return build_payload(
            count,
            sequence,
            online,
            targets,
            self.config.max_targets,
        )

    def _run(self) -> None:
        sender = None
        sequence = 0
        was_online = False
        ever_connected = False
        failure_logged = False
        try:
            if self.config.protocol == "modbus_tcp":
                sender = _ModbusTcpSender(self.config)
            elif self.config.protocol == "tcp_ouc":
                sender = _OpenUserTcpSender(self.config)
            elif self.config.protocol == "s7":
                sender = _S7Sender(self.config)
            else:
                raise ValueError(f"不支持的 PLC 协议：{self.config.protocol}")

            use_ouc_control = (
                self.config.protocol == "tcp_ouc"
                and self.config.control_enabled
            )
            while not self._stop_event.is_set():
                try:
                    if use_ouc_control:
                        assert isinstance(sender, _OpenUserTcpSender)
                        sender.connect()
                        commands, control_errors = sender.poll_commands()
                        self._accept_control_messages(
                            commands,
                            control_errors,
                        )

                    with self._lock:
                        latest = self._latest
                        control_status = self._control_status
                    if latest is None:
                        self._stop_event.wait(self.config.send_interval_sec)
                        continue

                    count, targets = latest
                    sequence = (sequence + 1) & 0xFFFF
                    sender.write(
                        self._build_sender_payload(
                            count,
                            sequence,
                            1,
                            targets,
                            control_status,
                        )
                    )
                    if not ever_connected:
                        self.logger.info(
                            "PLC 首次连接成功，已写入 %d 个 XYZ "
                            "坐标目标：%s:%s",
                            len(targets),
                            self.config.ip,
                            self.config.port,
                        )
                        ever_connected = True
                    was_online = True
                    if failure_logged:
                        self.logger.info("PLC 通讯已恢复")
                    failure_logged = False
                except Exception as exc:
                    was_online = False
                    if not failure_logged:
                        self.logger.error("PLC 通讯失败：%s", exc)
                        failure_logged = True
                    sender.close()

                self._stop_event.wait(self.config.send_interval_sec)
        except Exception as exc:
            self.logger.exception("PLC 发送线程异常退出：%s", exc)
        finally:
            if sender is not None:
                if was_online:
                    with self._lock:
                        latest = self._latest
                        control_status = self._control_status
                    if latest is not None:
                        count, targets = latest
                        sequence = (sequence + 1) & 0xFFFF
                        try:
                            # 程序退出时再发一帧在线=0。
                            sender.write(
                                self._build_sender_payload(
                                    count,
                                    sequence,
                                    0,
                                    targets,
                                    control_status,
                                )
                            )
                        except Exception:
                            pass
                sender.close()
            self.logger.info("PLC 发送线程已停止")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.config.timeout_sec + 1.0))
            self._thread = None

        logger = logging.getLogger("fruit_plc")
        for handler in list(logger.handlers):
            try:
                handler.flush()
                handler.close()
            finally:
                logger.removeHandler(handler)
