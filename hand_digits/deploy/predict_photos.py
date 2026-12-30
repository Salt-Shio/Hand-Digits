"""用匯出的 ONNX 模型辨識資料夾裡的照片，跟 Pi 上的跑法一樣，不需要 torch。

每張照片取邊長等於照片長邊、置中的正方形當固定框，照片外的部分補邊緣像素，
縮成模型輸入大小後預測。檔名是數字（例如 6.jpg）就當成正確答案對照。
輸出：{run}/my_hands.png，每張圖上方標「檔名：預測 機率」，錯的用紅字。

用法：python -m hand_digits.deploy.predict_photos runs/baseline/{時間} [--photos data/my_hands]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from hand_digits.data.views import VIEW_SIZE, normalize, read_photo, render_view
from hand_digits.gestures import CLASS_NAMES

ROOT = Path(__file__).resolve().parents[2]
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}
TILES_PER_ROW = 4
CAPTION_HEIGHT = 34
TOP_K = 3


def fixed_box_view(image, size):
    """照片置中放進正方形固定框，邊長等於照片長邊。"""
    height, width = image.shape[:2]
    return render_view(image, (width / 2, height / 2), max(width, height), size)


def softmax(logits):
    exponents = np.exp(logits - logits.max())
    return exponents / exponents.sum()


def caption_tile(text, correct):
    tile = np.full((CAPTION_HEIGHT, VIEW_SIZE, 3), 255, np.uint8)
    color = (0, 120, 0) if correct else (200, 0, 0)
    cv2.putText(tile, text, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--photos", type=Path, default=ROOT / "data" / "my_hands")
    arguments = parser.parse_args()

    input_size = json.loads((arguments.run_dir / "config.json").read_text("utf-8"))["input_size"]
    session = ort.InferenceSession(str(arguments.run_dir / "model.onnx"),
                                   providers=["CPUExecutionProvider"])
    paths = sorted(p for p in arguments.photos.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"{arguments.photos} 裡沒有照片")

    tiles = []
    for path in paths:
        image = read_photo(path)
        model_input = normalize(fixed_box_view(image, input_size))[None]
        probabilities = softmax(session.run(None, {"image": model_input})[0][0])
        ranking = np.argsort(probabilities)[::-1][:TOP_K]
        predicted = CLASS_NAMES[ranking[0]]
        correct = path.stem not in CLASS_NAMES or path.stem == predicted
        print(f"{path.name}：" + "  ".join(f"{CLASS_NAMES[i]} {probabilities[i]:.2f}" for i in ranking)
              + ("" if correct else "  ← 錯"))
        caption = caption_tile(f"{path.stem}: {predicted} {probabilities[ranking[0]]:.2f}", correct)
        tiles.append(np.concatenate([caption, fixed_box_view(image, VIEW_SIZE)]))

    blank = np.full_like(tiles[0], 255)
    tiles += [blank] * (-len(tiles) % TILES_PER_ROW)
    grid = np.concatenate([np.concatenate(tiles[i : i + TILES_PER_ROW], axis=1)
                           for i in range(0, len(tiles), TILES_PER_ROW)])
    out_path = arguments.run_dir / "my_hands.png"
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"無法編碼 {out_path}")
    encoded.tofile(out_path)  # cv2.imwrite 在 Windows 寫不進非 ASCII 路徑
    print(out_path)


if __name__ == "__main__":
    main()
