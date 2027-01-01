"""訓練時的資料增強與類別平衡抽樣。

每個視窗隨機旋轉、縮放、平移、左右翻轉，再調整亮度與對比，部分樣本再模擬背光。
數字是靠哪幾根手指伸出來分辨，跟角度、左右手無關，所以這些變換不會改變標籤。
"""
import numpy as np

from hand_digits.data.views import VIEW_SIZE, render_view

CONTEXT = 1.35  # 手的視窗邊長是手框長邊的幾倍，不增強時用這個值
CONTEXT_RANGE = (1.2, 1.5)  # 增強時視窗在這個範圍內縮放，對應 Pi 固定框裡手的大小
SCALE_RANGE = (CONTEXT / CONTEXT_RANGE[1], CONTEXT / CONTEXT_RANGE[0])
ROTATION_DEGREES = 90  # 6 比的方向和 HaGRID 的 call 差 90 度，範圍要涵蓋它
SHIFT_FRACTION = 0.08  # 手的中心最多偏離畫面中心邊長的 8%，再大手指會被切掉
BRIGHTNESS_RANGE = (0.4, 1.3)  # 往暗的方向放寬，對應光線不足的房間
CONTRAST_RANGE = (0.7, 1.3)
BACKLIGHT_PROBABILITY = 0.3  # 多少比例的樣本模擬背光
BACKLIGHT_RANGE = (0.4, 0.8)  # 背光時手附近乘上的亮度，背景不變
BACKLIGHT_RADIUS = 0.6  # 變暗範圍的半徑是手框長邊的幾倍，往外用高斯漸層恢復原本亮度
# 增強後的視窗在照片上最遠伸到中心外幾倍 side（旋轉 45 度、縮到最小、平移到最大時）
VIEW_REACH = (np.sqrt(2) / 2 + SHIFT_FRACTION) / SCALE_RANGE[0]


def random_view(rng, size=VIEW_SIZE):
    """隨機抽一組 render_view 的幾何參數。"""
    return {
        "angle": rng.uniform(-ROTATION_DEGREES, ROTATION_DEGREES),
        "scale": np.exp(rng.uniform(*np.log(SCALE_RANGE))),
        "shift": tuple(rng.uniform(-SHIFT_FRACTION, SHIFT_FRACTION, 2) * size),
        "flip": rng.random() < 0.5,
    }


def adjust_colors(image, brightness, contrast):
    """整張圖的亮度、對比各乘上一個倍數。"""
    mean = image.mean()
    image = (image.astype(np.float32) - mean) * contrast + mean * brightness
    return np.clip(image, 0, 255).astype(np.uint8)


def backlight(image, hand_center, hand_side, darkness):
    """只把手附近乘上 darkness、背景不變，模擬手背光、背景很亮的畫面。"""
    height, width = image.shape[:2]
    y, x = np.ogrid[:height, :width]
    distance2 = ((x - hand_center[0]) ** 2 + (y - hand_center[1]) ** 2) / (BACKLIGHT_RADIUS * hand_side) ** 2
    factor = 1 - (1 - darkness) * np.exp(-distance2)
    return np.clip(image * factor[..., None], 0, 255).astype(np.uint8)


def hand_in_view(view_params, size):
    """手的中心與手框長邊在增強後視窗裡的位置和大小（以輸出像素計）。"""
    shift_x, shift_y = view_params["shift"]
    hand_x = size / 2 + shift_x
    if view_params["flip"]:
        hand_x = size - hand_x
    return (hand_x, size / 2 + shift_y), size * view_params["scale"] / CONTEXT


def augmented_view(image, center, side, rng, size=VIEW_SIZE):
    """從照片裁出一個隨機增強的視窗（RGB uint8）。"""
    view_params = random_view(rng, size)
    view = render_view(image, center, side, size, **view_params)
    view = adjust_colors(view, rng.uniform(*BRIGHTNESS_RANGE), rng.uniform(*CONTRAST_RANGE))
    if rng.random() < BACKLIGHT_PROBABILITY:
        view = backlight(view, *hand_in_view(view_params, size), rng.uniform(*BACKLIGHT_RANGE))
    return view


def balanced_weights(digits):
    """每個樣本的抽樣機率，讓 0 到 8 與無手勢（-1）各類被抽到的機會相同。"""
    labels, inverse, counts = np.unique(digits, return_inverse=True, return_counts=True)
    weights = 1.0 / (counts[inverse] * len(labels))
    return weights / weights.sum()
