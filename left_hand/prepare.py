"""把 HaGRIDv2 照片裁成手部影像，存成 data/crops/{train,val,test}.npz（RGB）。

每張裁切邊長為手部標註框長邊的 CONTEXT 倍，手在正中間。
資料切分沿用官方 train/val/test，同一個人只會出現在其中一份。

用法：python left_hand/prepare.py
"""
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from gestures import HAGRID_CLASSES, HAGRID_TO_DIGIT, NONE_LABEL

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
IMAGE_DIR = DATA_DIR / "hagrid" / "images"
ANNOTATION_DIR = DATA_DIR / "hagrid" / "annotations"
OUTPUT_DIR = DATA_DIR / "crops"
SPLITS = ("train", "val", "test")

CROP_SIZE = 192
CONTEXT = 2.0
MIN_HAND_PIXELS = 48  # 手在原圖中太小就沒有手指細節，不採用
BACKGROUND_EVERY = 4  # 每幾張照片取一張沒有手的背景
BACKGROUND_TRIES = 20


def crop_square(image, center_x, center_y, side):
    scale = CROP_SIZE / side
    matrix = np.float32(
        [
            [scale, 0, CROP_SIZE / 2 - center_x * scale],
            [0, scale, CROP_SIZE / 2 - center_y * scale],
        ]
    )
    if scale < 1:  # 先縮小整張圖，避免直接取樣產生鋸齒
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        matrix[:, :2] = np.eye(2)
    crop = cv2.warpAffine(
        image, matrix, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def random_background(image, boxes, rng):
    """在不碰到任何手的位置隨機取一塊背景，找不到則回傳 None。"""
    height, width = image.shape[:2]
    for _ in range(BACKGROUND_TRIES):
        side = rng.uniform(0.25, 0.6) * min(height, width)
        left, top = rng.uniform(0, width - side), rng.uniform(0, height - side)
        if all(
            left + side < x or x + w < left or top + side < y or y + h < top
            for x, y, w, h in boxes
        ):
            return crop_square(image, left + side / 2, top + side / 2, side)
    return None


def process_image(task):
    """回傳這張照片產生的 (裁切, 標籤, 類別索引) 清單，以及因手太小略過的數量。"""
    path, annotation = task
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"無法讀取影像：{path}")
    height, width = image.shape[:2]
    boxes = [(x * width, y * height, w * width, h * height) for x, y, w, h in annotation["bboxes"]]
    samples, too_small = [], 0
    for (x, y, w, h), label in zip(boxes, annotation["labels"]):
        if label not in HAGRID_CLASSES:
            continue
        if max(w, h) < MIN_HAND_PIXELS:
            too_small += 1
            continue
        crop = crop_square(image, x + w / 2, y + h / 2, max(w, h) * CONTEXT)
        samples.append((crop, HAGRID_TO_DIGIT.get(label, NONE_LABEL), HAGRID_CLASSES.index(label)))
    seed = zlib.crc32(path.stem.encode())
    if seed % BACKGROUND_EVERY == 0:
        crop = random_background(image, boxes, np.random.default_rng(seed))
        if crop is not None:
            samples.append((crop, NONE_LABEL, len(HAGRID_CLASSES)))
    return samples, too_small


def collect_tasks(split):
    tasks, users = [], set()
    for class_name in HAGRID_CLASSES:
        annotations = json.loads((ANNOTATION_DIR / split / f"{class_name}.json").read_text("utf-8"))
        for path in sorted((IMAGE_DIR / class_name).iterdir()):
            annotation = annotations.get(path.stem)
            if annotation is not None and path.suffix != ".part":
                tasks.append((path, annotation))
                users.add(annotation["user_id"])
    return tasks, users


def main():
    cv2.setNumThreads(1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    names = np.array([*HAGRID_CLASSES, "background"])
    seen_users = {}
    with ProcessPoolExecutor(12) as pool:
        for split in SPLITS:
            tasks, seen_users[split] = collect_tasks(split)
            samples, too_small = [], 0
            for produced, skipped in pool.map(process_image, tasks, chunksize=32):
                samples += produced
                too_small += skipped
            crops, digits, classes = (np.array(column) for column in zip(*samples))
            np.savez(
                OUTPUT_DIR / f"{split}.npz", crops=crops, digits=digits, classes=classes,
                names=names,
            )
            counts = {str(n): int((classes == i).sum()) for i, n in enumerate(names)}
            print(f"{split}：{len(tasks)} 張照片、{len(seen_users[split])} 人、{len(crops)} 張裁切、"
                  f"手太小略過 {too_small}\n  {counts}", flush=True)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = len(seen_users[a] & seen_users[b])
        print(f"{a} 與 {b} 重複的人數：{shared}")


if __name__ == "__main__":
    main()
