"""把一次訓練的 best.pt 匯出成 ONNX，量參數量、運算量與 CPU 單執行緒推論時間。

輸出在同一個 run 資料夾：model.onnx、speed.json。
PC 上量到的時間只能比較模型之間的快慢，Pi 5 上的實際時間要在 Pi 上量。

用法：python -m hand_digits.deploy.export runs/baseline/{時間}
"""
import argparse
import copy
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from thop import profile

from hand_digits.train.evaluate import load_checkpoint

WARMUP_RUNS = 50
TIMED_RUNS = 500
MAX_ONNX_DIFF = 1e-3  # ONNX 與 PyTorch 輸出的最大容許差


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    arguments = parser.parse_args()

    model, checkpoint = load_checkpoint(arguments.run_dir)
    size = checkpoint["config"]["input_size"]
    dummy = torch.randn(1, 3, size, size)
    parameters = sum(p.numel() for p in model.parameters())
    macs, _ = profile(copy.deepcopy(model), inputs=(dummy,), verbose=False)

    onnx_path = arguments.run_dir / "model.onnx"
    torch.onnx.export(model, (dummy,), onnx_path, input_names=["image"], output_names=["logits"],
                      external_data=False)
    session = single_thread_session(onnx_path)
    with torch.no_grad():
        expected = model(dummy).numpy()
    difference = float(np.abs(session.run(None, {"image": dummy.numpy()})[0] - expected).max())
    if difference > MAX_ONNX_DIFF:
        raise RuntimeError(f"ONNX 與 PyTorch 輸出差 {difference}，超過 {MAX_ONNX_DIFF}")

    times = time_session(session, dummy.numpy())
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


if __name__ == "__main__":
    main()
