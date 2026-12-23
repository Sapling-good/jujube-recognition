"""
果子标注工具 - 单类别青枣/果子边界框标注
用法: python 标注果子.py
键盘操作:
  W - 下一张 | Q - 上一张
  1 - 当前类别（青枣）
  X   - 清除当前图片所有标注
  D   - 撤销最后一个标注
  S   - 切换选择模式（左键点选框，Delete 删除选中框）
  L   - 加载已有YOLO标注
  Esc - 保存并退出
鼠标操作:
  左键拖拽   - 画框（画框模式下）
  左键点击   - 选中/取消框（选择模式下）
  滚轮       - 放大/缩小（中心跟随鼠标）
  右键拖拽   - 平移视图
  每标注 3 张图片自动保存
"""

import cv2
import os
import math
import numpy as np
import time
from PIL import Image, ImageDraw, ImageFont


FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
]
FONT_PATH = next((path for path in FONT_CANDIDATES if os.path.exists(path)), None)
_FONT_CACHE = {}


def get_font(size):
    if size not in _FONT_CACHE:
        if FONT_PATH:
            _FONT_CACHE[size] = ImageFont.truetype(FONT_PATH, size)
        else:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def draw_text_items(image, items):
    """用 PIL 绘制中文，避免 OpenCV putText 把汉字显示成问号。"""
    if not items:
        return image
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


def imread_zh(path):
    """OpenCV不支持中文路径，用np.fromfile+imdecode绕过"""
    data = np.fromfile(path, dtype=np.uint8)
    if data is None or len(data) == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_zh(path, img):
    """OpenCV不支持中文路径，用imencode+tofile绕过"""
    ext = os.path.splitext(path)[1]
    success, encoded = cv2.imencode(ext, img)
    if success:
        encoded.tofile(path)
        return True
    return False

# ====== 配置 ======
DATASET_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "果子数据集"
)
TRAIN_IMAGE_DIR = os.path.join(DATASET_DIR, "images", "train")
TRAIN_LABEL_DIR = os.path.join(DATASET_DIR, "labels", "train")
FLAT_IMAGE_DIR = os.path.join(DATASET_DIR, "images")
FLAT_LABEL_DIR = os.path.join(DATASET_DIR, "labels")


def count_supported_images(directory):
    if not os.path.isdir(directory):
        return 0
    return sum(
        name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        for name in os.listdir(directory)
    )


# 优先使用 images/train；如果用户直接把图片放在 images 下，则自动使用扁平目录。
if count_supported_images(TRAIN_IMAGE_DIR) > 0:
    IMAGE_DIR = TRAIN_IMAGE_DIR
    LABEL_DIR = TRAIN_LABEL_DIR
else:
    IMAGE_DIR = FLAT_IMAGE_DIR
    LABEL_DIR = FLAT_LABEL_DIR

os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(LABEL_DIR, exist_ok=True)

IMG_SIZE = 1280
DISPLAY_MAX_W = 1280
DISPLAY_MAX_H = 800
MAX_ZOOM = 4.0            # 最大放大倍数
MAX_VIEW_PIXELS = 15000000  # 放大后单帧最多处理的像素数（防卡顿）

CLASS_NAMES = {
    0: "青枣",
}

COLORS = {
    0: (0, 255, 0),    # 绿 - 青枣
}

KEY_MAP = {
    '1': 0,
}

# ====== 状态 ======
def is_valid_image(filepath):
    """检查图片是否能被OpenCV正常读取"""
    img = imread_zh(filepath)
    return img is not None

# 过滤掉损坏/无法读取的图片
all_files = sorted(
    [
        name
        for name in os.listdir(IMAGE_DIR)
        if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    ]
)
images = []
skipped = []
for f in all_files:
    if is_valid_image(os.path.join(IMAGE_DIR, f)):
        images.append(f)
    else:
        skipped.append(f)

if skipped:
    print(f"⚠ 跳过 {len(skipped)} 张无法读取的图片:")
    for s in skipped:
        print(f"   - {s}")
    print()

idx = 0
current_class = 0
boxes = []  # list of (cls_id, x1, y1, x2, y2)
drawing = False
start_x, start_y = -1, -1
img = None
display_img = None

# 视图状态（缩放/平移）
zoom = 1.0
ox = 0.0
oy = 0.0
view_scale = 1.0
panning = False
last_x = last_y = 0

edited = False            # 当前图片是否有未保存改动
annotated_since_save = 0  # 自上次自动保存以来改动过的图片数

select_mode = False       # 选择模式（True时左键点选框而不是画框）
selected = set()          # 当前选中的框索引集合


def get_display_target():
    """获取窗口当前显示区域大小（最大化/全屏后跟随窗口）"""
    try:
        x, y, w, h = cv2.getWindowImageRect("果子标注工具")
        if w > 0 and h > 0:
            return w, h
    except cv2.error:
        pass
    return DISPLAY_MAX_W, DISPLAY_MAX_H


def clamp_view():
    """限制图像偏移，保证至少部分可见；未放大时保持居中"""
    global ox, oy
    win_w, win_h = get_display_target()
    ih, iw = img.shape[:2]
    if iw == 0 or ih == 0:
        return
    fit = min(win_w / iw, win_h / ih)
    dw, dh = iw * fit * zoom, ih * fit * zoom
    if zoom <= 1.01:
        ox = (win_w - dw) / 2
        oy = (win_h - dh) / 2
        return
    half_w, half_h = win_w / 2, win_h / 2
    ox = max(min(ox, half_w), win_w - dw - half_w)
    oy = max(min(oy, half_h), win_h - dh - half_h)


def reset_view():
    """窗口尺寸变化/换图后重新居中（保持当前缩放）"""
    global ox, oy
    win_w, win_h = get_display_target()
    ih, iw = img.shape[:2]
    if iw == 0 or ih == 0:
        return
    fit = min(win_w / iw, win_h / ih)
    ox = (win_w - iw * fit * zoom) / 2
    oy = (win_h - ih * fit * zoom) / 2


def load_yolo_labels(img_name):
    """加载已有的YOLO标注"""
    global boxes
    selected.clear()  # 换图后选中状态作废
    label_path = os.path.join(LABEL_DIR, os.path.splitext(img_name)[0] + ".txt")
    boxes = []
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    cx, cy, w, h = map(float, parts[1:])
                    img_h, img_w = img.shape[:2]
                    x1 = int((cx - w / 2) * img_w)
                    y1 = int((cy - h / 2) * img_h)
                    x2 = int((cx + w / 2) * img_w)
                    y2 = int((cy + h / 2) * img_h)
                    boxes.append((cls_id, x1, y1, x2, y2))


def save_yolo_labels(img_name):
    """保存YOLO格式标注"""
    os.makedirs(LABEL_DIR, exist_ok=True)
    label_path = os.path.join(LABEL_DIR, os.path.splitext(img_name)[0] + ".txt")
    img_h, img_w = img.shape[:2]
    with open(label_path, "w") as f:
        for cls_id, x1, y1, x2, y2 in boxes:
            cx = (x1 + x2) / 2 / img_w
            cy = (y1 + y2) / 2 / img_h
            w = (x2 - x1) / img_w
            h = (y2 - y1) / img_h
            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def draw_boxes():
    """绘制标注框：按窗口尺寸等比显示 + 缩放/平移视图"""
    global display_img, view_scale
    win_w, win_h = get_display_target()
    ih, iw = img.shape[:2]
    fit = min(win_w / iw, win_h / ih)
    view_scale = fit * zoom
    dw = max(int(iw * view_scale), 1)
    dh = max(int(ih * view_scale), 1)
    scaled = cv2.resize(img, (dw, dh))
    # 画布：窗口大小，图像按偏移放置，裁掉窗口外部分
    canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    x0, y0 = int(ox), int(oy)
    sx, sy = max(0, -x0), max(0, -y0)
    ex, ey = min(dw, win_w - x0), min(dh, win_h - y0)
    if ex > sx and ey > sy:
        canvas[y0 + sy:y0 + ey, x0 + sx:x0 + ex] = scaled[sy:ey, sx:ex]
    display_img = canvas
    text_items = []

    for i, (cls_id, x1, y1, x2, y2) in enumerate(boxes):
        dx1, dy1 = int(x1 * view_scale) + x0, int(y1 * view_scale) + y0
        dx2, dy2 = int(x2 * view_scale) + x0, int(y2 * view_scale) + y0
        color = COLORS.get(cls_id, (255, 255, 255))
        cv2.rectangle(display_img, (dx1, dy1), (dx2, dy2), color, 2)
        if i in selected:
            # 选中的框：黄色加粗高亮
            cv2.rectangle(display_img, (dx1, dy1), (dx2, dy2), (0, 255, 255), 4)
        label = f"[{cls_id}] {CLASS_NAMES[cls_id]}"
        text_items.append((label, (dx1, max(dy1 - 22, 0)), color, 18))
    # 当前类别提示 + 模式
    mode_str = f"模式:选择({len(selected)})" if select_mode else "模式:画框"
    status1 = f"[{current_class}] {CLASS_NAMES[current_class]} | {len(boxes)} 个框 | {zoom:.1f}x | {mode_str}"
    text_items.append((status1, (10, max(win_h - 32, 0)), (0, 255, 255), 21))
    # 文件名
    status2 = f"图片 {idx + 1}/{len(images)}: {images[idx]}"
    text_items.append((status2, (10, 5), (255, 255, 255), 18))
    display_img = draw_text_items(display_img, text_items)


def hit_test(x, y):
    """窗口坐标 -> 原图坐标，返回点击命中的框索引（最上层优先），无命中返回 -1"""
    ix = (x - ox) / view_scale
    iy = (y - oy) / view_scale
    for i in range(len(boxes) - 1, -1, -1):
        _, x1, y1, x2, y2 = boxes[i]
        if x1 <= ix <= x2 and y1 <= iy <= y2:
            return i
    return -1


def toggle_select_at(x, y):
    """选择模式下点击：命中框则切换选中/取消，点空白处清空所有选中"""
    idx = hit_test(x, y)
    if idx == -1:
        selected.clear()
    elif idx in selected:
        selected.discard(idx)
    else:
        selected.add(idx)
    draw_boxes()
    cv2.imshow("果子标注工具", display_img)


def mouse_callback(event, x, y, flags, param):
    global drawing, start_x, start_y, boxes, edited, panning, last_x, last_y, zoom, ox, oy
    # 选择模式：左键单击选中/取消框；画框拖拽禁用
    if select_mode and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP):
        if event == cv2.EVENT_LBUTTONDOWN:
            start_x, start_y = x, y
        else:  # LBUTTONUP
            if abs(x - start_x) <= 5 and abs(y - start_y) <= 5:  # 视为单击
                toggle_select_at(x, y)
    elif event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_x, start_y = x, y
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        tmp = display_img.copy()
        cv2.rectangle(tmp, (start_x, start_y), (x, y), COLORS.get(current_class, (0, 255, 255)), 1)
        cv2.imshow("果子标注工具", tmp)
    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False
        if abs(x - start_x) > 5 and abs(y - start_y) > 5:
            # 窗口坐标 -> 原图坐标（减偏移，除视图缩放）
            ix1 = int((min(start_x, x) - ox) / view_scale)
            iy1 = int((min(start_y, y) - oy) / view_scale)
            ix2 = int((max(start_x, x) - ox) / view_scale)
            iy2 = int((max(start_y, y) - oy) / view_scale)
            ih, iw = img.shape[:2]
            ix1 = max(0, min(ix1, iw)); iy1 = max(0, min(iy1, ih))
            ix2 = max(0, min(ix2, iw)); iy2 = max(0, min(iy2, ih))
            boxes.append((current_class, ix1, iy1, ix2, iy2))
            edited = True
            draw_boxes()
            cv2.imshow("果子标注工具", display_img)
    elif event == cv2.EVENT_MOUSEWHEEL:
        # 滚轮缩放（中心跟随鼠标）
        delta = (flags >> 16) & 0xFFFF
        if delta >= 0x8000:
            delta -= 0x10000
        ih, iw = img.shape[:2]
        win_w, win_h = get_display_target()
        if iw > 0 and ih > 0 and win_w > 0 and win_h > 0:
            fit = min(win_w / iw, win_h / ih)
            max_zoom = min(MAX_ZOOM, math.sqrt(MAX_VIEW_PIXELS / (iw * ih)) / fit)
            max_zoom = max(max_zoom, 1.0)
            factor = 1.2 if delta > 0 else 1 / 1.2
            nz = max(1.0, min(zoom * factor, max_zoom))
            if nz != zoom:
                ix = (x - ox) / (fit * zoom)
                iy = (y - oy) / (fit * zoom)
                zoom = nz
                ox = x - ix * fit * zoom
                oy = y - iy * fit * zoom
                clamp_view()
                draw_boxes()
                cv2.imshow("果子标注工具", display_img)
    elif event == cv2.EVENT_RBUTTONDOWN:
        # 右键拖拽平移
        panning = True
        last_x, last_y = x, y
    elif event == cv2.EVENT_MOUSEMOVE and panning:
        ox += x - last_x
        oy += y - last_y
        last_x, last_y = x, y
        clamp_view()
        draw_boxes()
        cv2.imshow("果子标注工具", display_img)
    elif event == cv2.EVENT_RBUTTONUP:
        panning = False


def load_image():
    global img, idx, edited, zoom
    edited = False
    # 跳过无法读取的图片
    while idx < len(images):
        path = os.path.join(IMAGE_DIR, images[idx])
        img = imread_zh(path)
        if img is not None:
            break
        print(f"⚠ 跳过无法读取: {images[idx]}")
        idx += 1

    if img is None:
        return False

    h, w = img.shape[:2]
    if w != IMG_SIZE:
        scale = IMG_SIZE / w
        new_h = int(h * scale)
        img = cv2.resize(img, (IMG_SIZE, new_h))
    # 换图后重置缩放并居中
    zoom = 1.0
    reset_view()
    return True


def leave_image():
    """离开当前图片：有改动则保存；标注满3张自动保存并提示"""
    global edited, annotated_since_save
    if edited:
        save_yolo_labels(images[idx])
        annotated_since_save += 1
        edited = False
        if annotated_since_save >= 3:
            print(f">>> 已自动保存 {annotated_since_save} 张图片标注")
            annotated_since_save = 0


def main():
    global idx, current_class, boxes, annotated_since_save, edited, select_mode, selected

    cv2.namedWindow("果子标注工具", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("果子标注工具", mouse_callback)

    print("=" * 60)
    print("  果子标注工具 - 青枣/果子")
    print("=" * 60)
    print(f"  图片目录: {IMAGE_DIR}")
    print(f"  标注目录: {LABEL_DIR}")
    print(f"  找到 {len(images)} 张图片")
    print()
    print("  操作说明:")
    print("  ─────────────────────────────────────────────")
    print("  左键拖拽  - 画框")
    print("  滚轮      - 放大/缩小（中心跟随鼠标）")
    print("  右键拖拽  - 平移视图")
    print("  W         - 下一张  |  Q - 上一张")
    print("  1         - 青枣/果子（绿框）")
    print("  X         - 清除当前图片所有标注")
    print("  D         - 撤销最后一个标注框")
    print("  S         - 选择模式：左键点选框，Delete 删除选中框")
    print("  L         - 加载已有YOLO标注")
    print("  Esc       - 保存并退出")
    print("  每标注3张图片自动保存")
    print("  ─────────────────────────────────────────────")
    print()

    if len(images) == 0:
        print("错误：图片目录中没有可读取的图片！")
        print(f"请检查: {IMAGE_DIR}")
        return

    load_image()
    if img is None:
        print("错误：无法加载任何图片！")
        return

    # 初始窗口：高度800，宽度按图片比例（不超过1280），避免首屏留大黑边
    ih, iw = img.shape[:2]
    init_h = min(800, DISPLAY_MAX_H)
    init_w = min(int(init_h * iw / ih), DISPLAY_MAX_W)
    cv2.resizeWindow("果子标注工具", max(init_w, 200), init_h)

    load_yolo_labels(images[idx])
    draw_boxes()
    cv2.imshow("果子标注工具", display_img)

    while True:
        key = cv2.waitKey(1) & 0xFF

        # 无按键时：检测窗口尺寸变化（最大化/全屏），自动重绘保持比例
        if key == 255:
            ww, wh = get_display_target()
            if display_img is not None and (display_img.shape[1] != ww or display_img.shape[0] != wh):
                reset_view()
                draw_boxes()
                cv2.imshow("果子标注工具", display_img)
            time.sleep(0.02)
            continue

        key_char = chr(key).lower() if 32 <= key < 127 else None

        # ====== 删除选中的框（Delete / Backspace，需在选择模式下） ======
        if select_mode and key in (127, 8) and selected:
            n = len(selected)
            boxes = [b for i, b in enumerate(boxes) if i not in selected]
            edited = True
            selected.clear()
            draw_boxes()
            cv2.imshow("果子标注工具", display_img)
            print(f">>> 已删除选中 {n} 个框，剩余 {len(boxes)} 个")

        # ====== 切换类别（0-1） ======
        elif key_char and key_char in KEY_MAP:
            current_class = KEY_MAP[key_char]
            draw_boxes()
            cv2.imshow("果子标注工具", display_img)
            print(f">>> 当前类别: [{current_class}] {CLASS_NAMES[current_class]}")

        # ====== 导航：W下一张 / Q上一张 ======
        elif key_char == 'w':
            leave_image()
            idx = (idx + 1) % len(images)
            if not load_image():
                print("错误：无法加载图片，退出")
                break
            load_yolo_labels(images[idx])
            draw_boxes()
            cv2.imshow("果子标注工具", display_img)
            print(f">>> [{idx + 1}/{len(images)}] {images[idx]}  |  {len(boxes)}个框")

        elif key_char == 'q':
            leave_image()
            idx = (idx - 1) % len(images)
            if not load_image():
                print("错误：无法加载图片，退出")
                break
            load_yolo_labels(images[idx])
            draw_boxes()
            cv2.imshow("果子标注工具", display_img)
            print(f">>> [{idx + 1}/{len(images)}] {images[idx]}  |  {len(boxes)}个框")

        # ====== 操作 ======
        elif key_char == 'x':
            boxes = []
            selected.clear()
            edited = True
            draw_boxes()
            cv2.imshow("果子标注工具", display_img)
            print(">>> 已清除本图所有标注")

        elif key_char == 'd':
            if boxes:
                removed = boxes.pop()
                selected.clear()
                edited = True
                draw_boxes()
                cv2.imshow("果子标注工具", display_img)
                print(f">>> 已撤销: [{removed[0]}] {CLASS_NAMES[removed[0]]}")

        # ====== S 切换选择模式 ======
        elif key_char == 's':
            select_mode = not select_mode
            if not select_mode:
                selected.clear()
            draw_boxes()
            cv2.imshow("果子标注工具", display_img)
            print(f">>> 模式: {'选择(左键点框选中, Delete删除)' if select_mode else '画框'}")

        elif key_char == 'l':
            load_yolo_labels(images[idx])
            draw_boxes()
            cv2.imshow("果子标注工具", display_img)
            print(f">>> 已加载标注, {len(boxes)}个框")

        # ====== 退出（Esc） ======
        elif key == 27:
            leave_image()
            print(">>> 已保存并退出")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
