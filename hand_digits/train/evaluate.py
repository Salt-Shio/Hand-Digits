"""評估一次訓練的 best.pt：val、test 的每類召回率、混淆矩陣、認錯的圖。

輸出在同一個 run 資料夾：metrics.json、confusion_{split}.png、errors_{split}.png。

用法：python -m hand_digits.train.evaluate runs/baseline/{時間}
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from hand_digits.data.views import VIEW_SIZE
from hand_digits.gestures import CLASS_NAMES
from hand_digits.train.dataset import HandDataset
from hand_digits.train.metrics import confusion_matrix, per_class_recall, predict
from hand_digits.train.model import build_model
from hand_digits.train.train import make_loader

SPLITS = ("val", "test")
ERROR_TILES = 60
ERRORS_PER_ROW = 10
CAPTION_HEIGHT = 30


def load_checkpoint(run_dir):
    """回傳 (模型, checkpoint)，模型在 CPU 上、eval 模式。"""
    checkpoint = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint


def plot_confusion(confusion, title, path):
    """每列除以該列總數，格子裡寫張數。"""
    rates = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    figure, axis = plt.subplots(figsize=(8, 7))
    axis.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for row in range(len(CLASS_NAMES)):
        for column in range(len(CLASS_NAMES)):
            if confusion[row, column]:
                color = "white" if rates[row, column] > 0.5 else "black"
                axis.text(column, row, str(confusion[row, column]), ha="center", va="center",
                          fontsize=8, color=color)
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def error_grid(dataset, labels, predictions, rng):
    """隨機挑認錯的樣本，每張上方標「正確 -> 預測」，回傳拼圖（RGB）。沒有認錯的回傳 None。"""
    wrong = np.flatnonzero(labels != predictions)
    if len(wrong) == 0:
        return None
    picks = rng.choice(wrong, min(ERROR_TILES, len(wrong)), replace=False)
    tiles = []
    for index in picks:
        caption = np.full((CAPTION_HEIGHT, VIEW_SIZE, 3), 255, np.uint8)
        text = f"{CLASS_NAMES[labels[index]]} -> {CLASS_NAMES[predictions[index]]}"
        cv2.putText(caption, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 0, 0), 2)
        tiles.append(np.concatenate([caption, dataset.view(index, VIEW_SIZE)]))
    blank = np.full_like(tiles[0], 255)
    tiles += [blank] * (-len(tiles) % ERRORS_PER_ROW)
    rows = [np.concatenate(tiles[i : i + ERRORS_PER_ROW], axis=1)
            for i in range(0, len(tiles), ERRORS_PER_ROW)]
    return np.concatenate(rows)


def save_png(image, path):
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"無法編碼 {path}")
    encoded.tofile(path)  # cv2.imwrite 在 Windows 寫不進非 ASCII 路徑


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    arguments = parser.parse_args()

    model, checkpoint = load_checkpoint(arguments.run_dir)
    device = torch.device("cuda")
    model.to(device)
    input_size = checkpoint["config"]["input_size"]
    metrics = {"epoch": checkpoint["epoch"]}
    rng = np.random.default_rng(0)
    for split in SPLITS:
        dataset = HandDataset(split, input_size, augment=False)
        labels, predictions = predict(model, make_loader(dataset, 256, arguments.workers), device)
        confusion = confusion_matrix(labels, predictions)
        recall = per_class_recall(confusion)
        metrics[split] = {
            "macro_recall": float(recall.mean()),
            "accuracy": float((labels == predictions).mean()),
            "recall": {name: float(value) for name, value in zip(CLASS_NAMES, recall)},
            "confusion": confusion.tolist(),
        }
        plot_confusion(confusion, f"{split}  macro recall {recall.mean():.3f}",
                       arguments.run_dir / f"confusion_{split}.png")
        grid = error_grid(dataset, labels, predictions, rng)
        if grid is not None:
            save_png(grid, arguments.run_dir / f"errors_{split}.png")
        print(f"{split}：平均每類召回率 {recall.mean():.4f}，整體準確率 {metrics[split]['accuracy']:.4f}")
        print("  " + "  ".join(f"{name}:{value:.3f}" for name, value in zip(CLASS_NAMES, recall)))
    (arguments.run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), "utf-8",
    )


if __name__ == "__main__":
    main()
