"""評估用的預測與指標。"""
import numpy as np
import torch

from hand_digits.gestures import CLASS_NAMES


@torch.no_grad()
def predict(model, loader, device):
    """回傳 (正確類別, 預測類別)，都是 numpy 陣列。"""
    model.eval()
    labels, predictions = [], []
    for images, targets in loader:
        logits = model(images.to(device, non_blocking=True))
        predictions.append(logits.argmax(1).cpu().numpy())
        labels.append(targets.numpy())
    return np.concatenate(labels), np.concatenate(predictions)


def confusion_matrix(labels, predictions):
    """列是正確類別，欄是預測類別。"""
    count = len(CLASS_NAMES)
    return np.bincount(labels * count + predictions, minlength=count * count).reshape(count, count)


def per_class_recall(confusion):
    """每個類別有多少比例被認對。"""
    return confusion.diagonal() / np.maximum(confusion.sum(axis=1), 1)
