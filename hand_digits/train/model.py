"""模型架構。"""
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from hand_digits.gestures import CLASS_NAMES


def build_model(pretrained=True):
    """MobileNetV3-Small，最後一層換成 0 到 8 加無手勢共 10 類。"""
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASS_NAMES))
    return model
