"""左手數字辨識：把固定框裡的影像辨識成 0 到 8，沒有手勢是 None。

只需要 opencv、numpy、onnxruntime。用法見同資料夾的 README.md。
"""
import json
from collections import deque
from pathlib import Path
from typing import NamedTuple, Optional

import cv2
import numpy as np
import onnxruntime as ort

MODEL_DIR = Path(__file__).resolve().parent


class Prediction(NamedTuple):
    label: Optional[int]       # 0 到 8，沒有手勢是 None
    probability: float         # label 的機率
    probabilities: np.ndarray  # 每一類的機率，順序同 DigitRecognizer.labels


def square_box(image):
    """不是正方形時，短邊兩側複製邊緣像素補成正方形，跟訓練時視窗超出照片的補法一樣。"""
    height, width = image.shape[:2]
    if height == width:
        return image
    pad_y, pad_x = max(width - height, 0), max(height - width, 0)
    return cv2.copyMakeBorder(image, pad_y // 2, pad_y - pad_y // 2, pad_x // 2, pad_x - pad_x // 2,
                              cv2.BORDER_REPLICATE)


def label_name(label):
    """顯示用的文字：數字本身，沒有手勢是 none。"""
    return "none" if label is None else str(label)


def softmax(logits):
    exponents = np.exp(logits - logits.max())
    return exponents / exponents.sum()


class DigitRecognizer:
    """讀 model_dir 裡的 model.onnx 與 model.json。threads 是 onnxruntime 用幾個 CPU 執行緒。"""

    def __init__(self, model_dir=MODEL_DIR, threads=1):
        model_dir = Path(model_dir)
        description = json.loads((model_dir / "model.json").read_text("utf-8"))
        self.input_name = description["input"]["name"]
        self.input_size = description["input"]["shape"][1]
        self.labels = description["output"]["labels"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def model_input(self, box_image):
        """BGR uint8 的框內影像 → 模型輸入 RGB uint8 (1, size, size, 3)。"""
        if box_image is None or box_image.ndim != 3 or box_image.shape[2] != 3 or box_image.size == 0:
            raise ValueError("box_image 要是 opencv 的 BGR 彩色影像 (H, W, 3)")
        box = square_box(box_image)
        shrink = box.shape[0] > self.input_size
        resized = cv2.resize(box, (self.input_size, self.input_size),
                             interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
        return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)[None]

    def predict(self, box_image):
        """box_image：固定框裡的 BGR 影像（opencv 讀進來的格式），最好是正方形，手盡量填滿。"""
        logits = self.session.run(None, {self.input_name: self.model_input(box_image)})[0][0]
        probabilities = softmax(logits)
        best = int(probabilities.argmax())
        return Prediction(self.labels[best], float(probabilities[best]), probabilities)


class Stabilizer:
    """把逐幀結果穩定下來：最近 window 幀的機率取平均，最高那類到 threshold 才換成它，
    不到就維持上一個結果。一開始是 None（沒有手勢）。"""

    def __init__(self, labels, window=5, threshold=0.7):
        if window < 1:
            raise ValueError("window 至少要 1")
        self.labels = labels
        self.threshold = threshold
        self.history = deque(maxlen=window)
        self.label = None

    def update(self, prediction):
        """放進這一幀的 Prediction，回傳穩定後的結果：0 到 8 或 None。"""
        self.history.append(prediction.probabilities)
        average = np.mean(self.history, axis=0)
        best = int(average.argmax())
        if average[best] >= self.threshold:
            self.label = self.labels[best]
        return self.label

    def reset(self):
        self.history.clear()
        self.label = None
