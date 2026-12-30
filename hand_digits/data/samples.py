"""樣本清單的位置與讀取。

清單由 prepare.py 產生，每個樣本記錄：照片路徑（相對 IMAGE_DIR）、視窗中心、視窗邊長、數字、HaGRID 類別。
"""
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
IMAGE_DIR = DATA_DIR / "hagrid" / "images"
ANNOTATION_DIR = DATA_DIR / "hagrid" / "annotations"
SAMPLES_DIR = DATA_DIR / "samples"
SPLITS = ("train", "val", "test")


def load_samples(split):
    """回傳 dict：photos、centers (N, 2)、sides、digits、classes、names。"""
    with np.load(SAMPLES_DIR / f"{split}.npz") as data:
        return {key: data[key] for key in data.files}


def photo_path(relative):
    return IMAGE_DIR / str(relative)
