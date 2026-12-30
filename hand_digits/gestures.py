"""HaGRIDv2 類別與左手數字的對應（台灣的比法）。"""
import numpy as np

HAGRID_TO_DIGIT = {
    "fist": 0,
    "one": 1,
    "peace": 2,
    "two_up": 2,
    "three": 3,
    "four": 4,
    "palm": 5,
    "call": 6,
    "thumb_index": 7,
    "three2": 8,
}
NO_GESTURE_CLASS = "no_gesture"
HAGRID_CLASSES = (*HAGRID_TO_DIGIT, NO_GESTURE_CLASS)
NONE_LABEL = -1  # 無手勢

# 模型輸出的順序：0 到 8，最後一個是無手勢
CLASS_NAMES = (*(str(digit) for digit in range(9)), "none")
NONE_CLASS = len(CLASS_NAMES) - 1


def class_indices(digits):
    """把數字標籤（-1 是無手勢）轉成模型的類別索引。"""
    digits = np.asarray(digits)
    return np.where(digits == NONE_LABEL, NONE_CLASS, digits)
