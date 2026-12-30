"""把樣本清單包成 PyTorch Dataset：從原始照片裁出視窗，訓練時做增強。"""
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from hand_digits.data.augment import augmented_view
from hand_digits.data.samples import load_samples, photo_path
from hand_digits.data.views import read_photo, render_view
from hand_digits.gestures import class_indices

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(view):
    """RGB uint8 (H, W, 3) 轉成 ImageNet 正規化後的 float tensor (3, H, W)。"""
    image = (view.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


class HandDataset(Dataset):
    def __init__(self, split, input_size, augment, seed=0):
        self.samples = load_samples(split)
        self.labels = class_indices(self.samples["digits"])
        self.input_size = input_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def view(self, index, size=None):
        """第 index 個樣本的視窗（RGB uint8），size 預設為模型的輸入大小。"""
        size = size or self.input_size
        image = read_photo(photo_path(self.samples["photos"][index]))
        center, side = self.samples["centers"][index], self.samples["sides"][index]
        if self.augment:
            return augmented_view(image, center, side, self.rng, size)
        return render_view(image, center, side, size)

    def __getitem__(self, index):
        return to_tensor(self.view(index)), int(self.labels[index])


def seed_worker(worker_id):
    """每個 DataLoader worker 用不同的亂數，增強才不會重複。"""
    cv2.setNumThreads(1)
    get_worker_info().dataset.rng = np.random.default_rng(torch.initial_seed())
