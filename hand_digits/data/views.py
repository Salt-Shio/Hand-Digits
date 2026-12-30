"""從原始照片裁出模型的輸入視窗。"""
import cv2
import numpy as np

VIEW_SIZE = 192
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def normalize(view):
    """RGB uint8 (H, W, 3) 轉成模型輸入：ImageNet 正規化的 float32 (3, H, W)。"""
    image = (view.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def read_photo(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"無法讀取影像：{path}")
    return image


def render_view(image, center, side, size=VIEW_SIZE, angle=0.0, scale=1.0, shift=(0.0, 0.0),
                flip=False):
    """把照片中以 center 為中心、邊長 side 的正方形畫成 size×size 的 RGB 影像。

    angle：逆時針旋轉的角度。scale：大於 1 放大、小於 1 縮小。shift：以輸出像素計的平移。
    flip：左右翻轉。視窗超出照片的部分複製照片邊緣的像素，不鏡像，才不會補出假的手指。
    """
    center_x, center_y = center
    zoom = size * scale / side  # 每個照片像素對應幾個輸出像素
    if zoom < 1:  # 先縮小整張圖，避免直接取樣產生鋸齒
        image = cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
        center_x, center_y, zoom = center_x * zoom, center_y * zoom, 1.0
    matrix = cv2.getRotationMatrix2D((float(center_x), float(center_y)), angle, zoom)
    matrix[:, 2] += (size / 2 - center_x + shift[0], size / 2 - center_y + shift[1])
    view = cv2.warpAffine(
        image, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
    view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(view[:, ::-1]) if flip else view
