"""畫出訓練時模型實際看到的影像：照類別平衡抽樣，再從原始照片裁出增強後的視窗。

每列一個標籤（0 到 8、無手勢），每列 --per-row 張。加 --plain 則不做增強，看原本的視窗。

用法：python -m hand_digits.data.preview [--split train] [--per-row 10] [--seed 0] [--plain]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from hand_digits.data.augment import augmented_view, balanced_weights
from hand_digits.data.samples import load_samples, photo_path
from hand_digits.data.views import VIEW_SIZE, read_photo, render_view
from hand_digits.gestures import NONE_LABEL

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs" / "preview"
LABEL_WIDTH = 120
DRAWS_PER_TILE = 40  # 平衡抽樣下每個標籤平均抽到 4 倍 per_row 張，足夠填滿每列


def label_tile(text):
    tile = np.full((VIEW_SIZE, LABEL_WIDTH, 3), 255, np.uint8)
    cv2.putText(tile, text, (10, VIEW_SIZE // 2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
    return tile


def sample_view(samples, index, rng=None):
    """第 index 個樣本的視窗。給 rng 就做增強，不給就是原本的視窗。"""
    image = read_photo(photo_path(samples["photos"][index]))
    center, side = samples["centers"][index], samples["sides"][index]
    if rng is None:
        return render_view(image, center, side)
    return augmented_view(image, center, side, rng)


def label_grid(samples, per_row, rng, plain=False, labels=(*range(9), NONE_LABEL)):
    """照類別平衡抽樣，每個標籤一列，回傳整張拼圖（RGB）。"""
    digits = samples["digits"]
    drawn = rng.choice(len(digits), DRAWS_PER_TILE * per_row, p=balanced_weights(digits))
    rows = []
    for digit in labels:
        picks = drawn[digits[drawn] == digit][:per_row]
        if len(picks) < per_row:
            raise RuntimeError(f"標籤 {digit} 只抽到 {len(picks)} 張，請調大 DRAWS_PER_TILE")
        tiles = [sample_view(samples, i, None if plain else rng) for i in picks]
        name = "none" if digit == NONE_LABEL else str(digit)
        rows.append(np.concatenate([label_tile(name), *tiles], axis=1))
    return np.concatenate(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train")
    parser.add_argument("--per-row", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plain", action="store_true")
    arguments = parser.parse_args()

    grid = label_grid(
        load_samples(arguments.split), arguments.per_row, np.random.default_rng(arguments.seed),
        arguments.plain,
    )
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_plain" if arguments.plain else ""
    out_path = RUNS_DIR / f"{arguments.split}_seed{arguments.seed}{suffix}.png"
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"無法編碼 {out_path}")
    encoded.tofile(out_path)  # cv2.imwrite 在 Windows 寫不進非 ASCII 路徑
    print(out_path)


if __name__ == "__main__":
    main()
