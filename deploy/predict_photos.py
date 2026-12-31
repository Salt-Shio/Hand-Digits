"""辨識資料夾裡的照片，用來檢查比法。

每張照片整張當成固定框：不是正方形時，短邊兩側補邊緣像素成正方形。
檔名是數字（例如 6.jpg）就當成正確答案對照，檔名 none 代表沒有手勢。
印出每張的前三名，並輸出一張拼圖，每張圖上方標「檔名: 預測 機率」，錯的用紅字。

用法：python predict_photos.py 照片資料夾 [--output predictions.png]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from recognizer import DigitRecognizer, label_name, square_box

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}
TILE_SIZE = 192
TILES_PER_ROW = 4
CAPTION_HEIGHT = 34
TOP_K = 3


def read_photo(path):
    """用 imdecode 讀，路徑有中文也讀得到。"""
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"無法讀取影像：{path}")
    return image


def photo_tile(image, caption, correct):
    tile = cv2.resize(square_box(image), (TILE_SIZE, TILE_SIZE), interpolation=cv2.INTER_AREA)
    header = np.full((CAPTION_HEIGHT, TILE_SIZE, 3), 255, np.uint8)
    color = (0, 120, 0) if correct else (0, 0, 200)
    cv2.putText(header, caption, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return np.concatenate([header, tile])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", type=Path, help="照片資料夾")
    parser.add_argument("--output", type=Path, default=Path("predictions.png"), help="拼圖的存檔位置")
    arguments = parser.parse_args()

    recognizer = DigitRecognizer()
    known_answers = {label_name(label) for label in recognizer.labels}
    paths = sorted(p for p in arguments.photos.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"{arguments.photos} 裡沒有照片")

    tiles = []
    for path in paths:
        image = read_photo(path)
        prediction = recognizer.predict(image)
        predicted = label_name(prediction.label)
        correct = path.stem not in known_answers or path.stem == predicted
        ranking = prediction.probabilities.argsort()[::-1][:TOP_K]
        print(f"{path.name}：" + "  ".join(
            f"{label_name(recognizer.labels[i])} {prediction.probabilities[i]:.2f}" for i in ranking)
              + ("" if correct else "  ← 錯"))
        tiles.append(photo_tile(image, f"{path.stem}: {predicted} {prediction.probability:.2f}", correct))

    blank = np.full_like(tiles[0], 255)
    tiles += [blank] * (-len(tiles) % TILES_PER_ROW)
    grid = np.concatenate([np.concatenate(tiles[i : i + TILES_PER_ROW], axis=1)
                           for i in range(0, len(tiles), TILES_PER_ROW)])
    ok, encoded = cv2.imencode(".png", grid)
    if not ok:
        raise RuntimeError(f"無法編碼 {arguments.output}")
    encoded.tofile(arguments.output)  # cv2.imwrite 在 Windows 寫不進非 ASCII 路徑
    print(arguments.output)


if __name__ == "__main__":
    main()
