"""把一次訓練的 best.pt 匯出成 ONNX，量參數量、運算量與 CPU 單執行緒推論時間。

匯出的模型把正規化包在裡面：輸入是 RGB uint8 (1, H, W, 3)，輸出是每一類的 logits。
用部署包 deploy/ 的人只要把框裡的影像縮成 H×W 丟進去，不用知道訓練時怎麼正規化。

輸出在同一個 run 資料夾：model.onnx、model.json、speed.json。
加 --publish 會再把 model.onnx、model.json 複製進 deploy/。
PC 上量到的時間只能比較模型之間的快慢，Pi 5 上的實際時間要在 Pi 上量。

用法：python -m hand_digits.train.export runs/baseline/{時間} [--publish]
"""
import argparse
import copy
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from thop import profile

from hand_digits.data.views import IMAGENET_MEAN, IMAGENET_STD, normalize
from hand_digits.gestures import CLASS_NAMES, NONE_CLASS
from hand_digits.train.evaluate import load_checkpoint

ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = ROOT / "deploy"
WARMUP_RUNS = 50
TIMED_RUNS = 500
MAX_ONNX_DIFF = 1e-3  # ONNX 與 PyTorch 輸出的最大容許差


class WithNormalization(torch.nn.Module):
    """RGB uint8 (N, H, W, 3) → 跟 views.normalize 一樣的正規化 → 分類模型。"""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.from_numpy(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.from_numpy(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image):
        # permute 後是 channels_last 的排列，不轉回連續，匯出器會在 SE 區塊插 as_strided，推論慢一倍
        image = image.permute(0, 3, 1, 2).contiguous().float() / 255
        return self.model((image - self.mean) / self.std)


def single_thread_session(onnx_path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])


def time_session(session, image):
    """回傳每次推論的毫秒數陣列。"""
    for _ in range(WARMUP_RUNS):
        session.run(None, {"image": image})
    times = []
    for _ in range(TIMED_RUNS):
        start = time.perf_counter()
        session.run(None, {"image": image})
        times.append((time.perf_counter() - start) * 1000)
    return np.array(times)


def model_description(run_dir, size):
    """部署包讀的模型說明：輸入格式與每個輸出位置代表的數字，無手勢是 null。"""
    labels = [None if index == NONE_CLASS else int(name) for index, name in enumerate(CLASS_NAMES)]
    return {
        "input": {"name": "image", "shape": [1, size, size, 3], "dtype": "uint8", "channels": "RGB"},
        "output": {"name": "logits", "labels": labels},
        "run": run_dir.resolve().relative_to(ROOT).as_posix(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--publish", action="store_true", help="把模型複製進 deploy/")
    arguments = parser.parse_args()

    model, checkpoint = load_checkpoint(arguments.run_dir)
    size = checkpoint["config"]["input_size"]
    parameters = sum(p.numel() for p in model.parameters())
    macs, _ = profile(copy.deepcopy(model), inputs=(torch.zeros(1, 3, size, size),), verbose=False)

    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (1, size, size, 3), dtype=np.uint8)
    onnx_path = arguments.run_dir / "model.onnx"
    torch.onnx.export(WithNormalization(model).eval(), (torch.from_numpy(image),), onnx_path,
                      input_names=["image"], output_names=["logits"], external_data=False)
    session = single_thread_session(onnx_path)
    with torch.no_grad():  # 用訓練時的 normalize 算期望值，確認包進模型的正規化跟訓練一致
        expected = model(torch.from_numpy(normalize(image[0])[None])).numpy()
    difference = float(np.abs(session.run(None, {"image": image})[0] - expected).max())
    if difference > MAX_ONNX_DIFF:
        raise RuntimeError(f"ONNX 與 PyTorch 輸出差 {difference}，超過 {MAX_ONNX_DIFF}")

    description_path = arguments.run_dir / "model.json"
    description_path.write_text(
        json.dumps(model_description(arguments.run_dir, size), indent=2, ensure_ascii=False), "utf-8")

    times = time_session(session, image)
    speed = {
        "input_size": size,
        "parameters": int(parameters),
        "macs": int(macs),
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_max_abs_diff": difference,
        "cpu": platform.processor(),
        "cpu_single_thread_ms": {"median": float(np.median(times)),
                                 "p95": float(np.percentile(times, 95))},
    }
    (arguments.run_dir / "speed.json").write_text(json.dumps(speed, indent=2, ensure_ascii=False),
                                                  "utf-8")
    print(f"參數 {parameters / 1e6:.2f}M，運算 {macs / 1e6:.1f}M MACs，ONNX {speed['onnx_bytes'] / 1e6:.1f} MB")
    print(f"CPU 單執行緒：中位數 {speed['cpu_single_thread_ms']['median']:.2f} ms，"
          f"p95 {speed['cpu_single_thread_ms']['p95']:.2f} ms（{speed['cpu']}）")

    if arguments.publish:
        for path in (onnx_path, description_path):
            shutil.copy2(path, DEPLOY_DIR / path.name)
        print(f"已複製到 {DEPLOY_DIR}")


if __name__ == "__main__":
    main()
