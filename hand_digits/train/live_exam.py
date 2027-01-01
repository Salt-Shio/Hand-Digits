"""用相機錄影的框內畫面考一次訓練匯出的 model.onnx。

考題是 live.py --record 錄的影片，照預設框（畫面高度 0.6 倍）裁出、縮成 128×128 的 BGR 畫面，
存成 data/live/{考題}_crops.npy。正確答案是看畫面分段標的，每段頭尾各去掉 15 幀，避開換手勢的過程。
這些畫面只拿來考試，不拿來訓練。

輸出：{run}/live_exam.json，每個考題每個數字的逐幀正確率與預測分布。

用法：python -m hand_digits.train.live_exam runs/{實驗}/{時間}
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from hand_digits.gestures import CLASS_NAMES, NONE_LABEL, class_indices

ROOT = Path(__file__).resolve().parents[2]
LIVE_DIR = ROOT / "data" / "live"

# 考題：{名稱: {數字: [(起始幀, 結束幀), ...]}}，結束幀不含，無手勢是 NONE_LABEL
EXAMS = {
    "backlit": {  # 背光、拳頭偏小、相機從下往上拍（第一段 zero_one.mp4，已被蓋掉）
        0: [(345, 585), (615, 785), (815, 1235), (1455, 1535)],
        1: [(1275, 1405)],
    },
    "bright": {  # 光線充足、拳頭填滿框（現在的 zero_one.mp4）
        0: [(2055, 2625), (2715, 2800)],
    },
    "digits": {  # 0 到 8 依序比一次（digits.mp4）。6 前段直立、後段橫放
        NONE_LABEL: [(15, 315)],
        0: [(385, 682)],
        1: [(713, 866)],
        2: [(897, 938)],
        3: [(969, 986)],
        4: [(1017, 1611)],
        5: [(1642, 1701)],
        6: [(1732, 1802), (1865, 2040)],
        7: [(2078, 2094)],
        8: [(2125, 2182)],
    },
}


def predict_classes(session, crops):
    """BGR 畫面 (N, H, W, 3) → 每張的類別編號。匯出的模型一次吃一張。"""
    input_size = session.get_inputs()[0].shape[1]
    predictions = []
    for crop in crops:
        if crop.shape[0] != input_size:
            crop = cv2.resize(crop, (input_size, input_size), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_BGR2RGB)
        predictions.append(int(session.run(None, {"image": image[None]})[0][0].argmax()))
    return np.array(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    arguments = parser.parse_args()

    session = ort.InferenceSession(str(arguments.run_dir / "model.onnx"),
                                   providers=["CPUExecutionProvider"])
    results = {}
    for exam, segments in EXAMS.items():
        crops = np.load(LIVE_DIR / f"{exam}_crops.npy", mmap_mode="r")
        results[exam] = {}
        for digit, ranges in segments.items():
            frames = np.concatenate([np.arange(start, end) for start, end in ranges])
            predicted = predict_classes(session, crops[frames])
            counts = {CLASS_NAMES[k]: int(n) for k, n in zip(*np.unique(predicted, return_counts=True))}
            target = int(class_indices(digit))
            accuracy = float(np.mean(predicted == target))
            results[exam][CLASS_NAMES[target]] = {"frames": len(frames), "accuracy": accuracy,
                                                  "predicted": counts}
            print(f"{exam} 的 {CLASS_NAMES[target]}（{len(frames)} 幀）：正確率 {accuracy:.3f}  預測 {counts}")
    (arguments.run_dir / "live_exam.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
