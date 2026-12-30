"""HaGRIDv2 類別與左手數字的對應。"""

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
    "three_gun": 8,
}
NO_GESTURE_CLASS = "no_gesture"
HAGRID_CLASSES = (*HAGRID_TO_DIGIT, NO_GESTURE_CLASS)
NONE_LABEL = -1  # 無手勢
