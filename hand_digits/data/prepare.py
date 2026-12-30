"""整理 HaGRIDv2 的樣本清單，存成 data/samples/{train,val,test}.npz。

不存像素，只存每個樣本在哪張照片、視窗中心與邊長、標籤。訓練時再從原始照片裁，
旋轉、縮小、平移才會用到照片裡真的畫面，不會補出假的內容。

手的視窗以標註框為中心，邊長是框長邊的 CONTEXT 倍（定義在 augment.py）。
每 BACKGROUND_EVERY 張照片另取一塊背景當「無手勢」，資料增強後的範圍也碰不到任何手。
資料切分沿用官方 train/val/test，同一個人只會出現在其中一份。

用法：python -m hand_digits.data.prepare
"""
import json
import zlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from hand_digits.data.augment import CONTEXT, VIEW_REACH
from hand_digits.data.samples import ANNOTATION_DIR, IMAGE_DIR, SAMPLES_DIR, SPLITS
from hand_digits.data.views import read_photo
from hand_digits.gestures import HAGRID_CLASSES, HAGRID_TO_DIGIT, NONE_LABEL

MIN_HAND_PIXELS = 48  # 手在原圖中太小就沒有手指細節，不採用
BACKGROUND_EVERY = 4  # 每幾張照片取一塊背景
BACKGROUND_TRIES = 20
BACKGROUND_SIDE_RANGE = (0.15, 0.4)  # 背景視窗邊長佔照片短邊的比例
BACKGROUND_CLASS = len(HAGRID_CLASSES)


def overlaps(a, b):
    """兩個 (x, y, w, h) 框是否相交。"""
    return not (a[0] + a[2] < b[0] or b[0] + b[2] < a[0] or a[1] + a[3] < b[1] or b[1] + b[3] < a[1])


def random_background(width, height, boxes, rng):
    """回傳一塊背景的 (中心, 邊長)，增強後最遠會看到的範圍也不碰到任何手。找不到則回傳 None。"""
    for _ in range(BACKGROUND_TRIES):
        side = rng.uniform(*BACKGROUND_SIDE_RANGE) * min(width, height)
        center = rng.uniform(side / 2, width - side / 2), rng.uniform(side / 2, height - side / 2)
        reach = side * VIEW_REACH
        area = (center[0] - reach, center[1] - reach, 2 * reach, 2 * reach)
        if not any(overlaps(area, box) for box in boxes):
            return center, side
    return None


def process_photo(task):
    """回傳這張照片的樣本清單與因手太小略過的數量。

    每個樣本是 (照片相對路徑, 中心 x, 中心 y, 邊長, 數字, 類別索引)。
    """
    path, annotation = task
    height, width = read_photo(path).shape[:2]  # 跟訓練用同一套讀法，寬高才一致
    relative = path.relative_to(IMAGE_DIR).as_posix()
    boxes = [(x * width, y * height, w * width, h * height) for x, y, w, h in annotation["bboxes"]]
    samples, too_small = [], 0
    for (x, y, w, h), label in zip(boxes, annotation["labels"]):
        if label not in HAGRID_CLASSES:
            continue
        if max(w, h) < MIN_HAND_PIXELS:
            too_small += 1
            continue
        samples.append((relative, x + w / 2, y + h / 2, max(w, h) * CONTEXT,
                        HAGRID_TO_DIGIT.get(label, NONE_LABEL), HAGRID_CLASSES.index(label)))
    seed = zlib.crc32(path.stem.encode())
    if seed % BACKGROUND_EVERY == 0:
        background = random_background(width, height, boxes, np.random.default_rng(seed))
        if background is not None:
            (center_x, center_y), side = background
            samples.append((relative, center_x, center_y, side, NONE_LABEL, BACKGROUND_CLASS))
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
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    names = np.array([*HAGRID_CLASSES, "background"])
    seen_users = {}
    with ProcessPoolExecutor(12) as pool:
        for split in SPLITS:
            tasks, seen_users[split] = collect_tasks(split)
            samples, too_small = [], 0
            for produced, skipped in pool.map(process_photo, tasks, chunksize=32):
                samples += produced
                too_small += skipped
            photos, center_x, center_y, sides, digits, classes = zip(*samples)
            classes = np.array(classes)
            np.savez(
                SAMPLES_DIR / f"{split}.npz",
                photos=np.array(photos),
                centers=np.stack([center_x, center_y], axis=1).astype(np.float32),
                sides=np.array(sides, np.float32),
                digits=np.array(digits),
                classes=classes,
                names=names,
            )
            counts = {str(n): int((classes == i).sum()) for i, n in enumerate(names)}
            print(f"{split}：{len(tasks)} 張照片、{len(seen_users[split])} 人、{len(samples)} 個樣本、"
                  f"手太小略過 {too_small}\n  {counts}", flush=True)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = len(seen_users[a] & seen_users[b])
        print(f"{a} 與 {b} 重複的人數：{shared}")


if __name__ == "__main__":
    main()
