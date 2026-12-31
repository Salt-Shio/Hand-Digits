"""接相機即時辨識左手數字。

畫面左右翻轉成鏡子，左手在畫面左邊。把左手放進左半邊的方框裡比數字，手盡量填滿框。
按 q 或 Esc 離開。加 --record 會把相機畫面（翻轉後、沒畫框和文字）錄成 mp4，
比手勢時不用碰鍵盤，之後可以拿影片逐幀重跑模型。

用法：python live.py [--camera 0] [--box 0.6] [--debug] [--record 影片.mp4]
"""
import argparse
import time
from pathlib import Path

import cv2

from recognizer import DigitRecognizer, Stabilizer, label_name

WINDOW_NAME = "left hand digits"
BOX_COLOR = (0, 200, 0)
TEXT_COLOR = (0, 255, 255)
TOP_K = 3
FPS_SMOOTHING = 0.9  # FPS 顯示用的指數平均，越大越平滑
DEFAULT_RECORD_FPS = 30  # 相機回報不出 FPS 時，錄影用的 FPS


def fixed_box(frame_shape, box_fraction):
    """左半邊中間的正方形框，回傳 (x, y, 邊長)。"""
    height, width = frame_shape[:2]
    side = min(int(height * box_fraction), width // 2, height)
    x = max(width // 4 - side // 2, 0)
    y = (height - side) // 2
    return x, y, side


def open_recorder(path, camera, frame_shape):
    """mp4 錄影器。路徑用英文，opencv 在 Windows 寫不進中文路徑。"""
    fps = camera.get(cv2.CAP_PROP_FPS)
    height, width = frame_shape[:2]
    recorder = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                               fps if fps > 0 else DEFAULT_RECORD_FPS, (width, height))
    if not recorder.isOpened():
        raise RuntimeError(f"無法建立錄影檔 {path}，路徑請用英文")
    return recorder


def draw_text(frame, text, origin, scale):
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, TEXT_COLOR, 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="相機編號，預設 0")
    parser.add_argument("--box", type=float, default=0.6, help="框的邊長是畫面高度的幾倍，預設 0.6")
    parser.add_argument("--debug", action="store_true", help="多顯示前三名機率、推論時間、FPS")
    parser.add_argument("--record", type=Path, help="把相機畫面錄成這個 mp4 檔")
    arguments = parser.parse_args()
    if not 0 < arguments.box <= 1:
        parser.error("--box 要在 0 到 1 之間")

    recognizer = DigitRecognizer()
    stabilizer = Stabilizer(recognizer.labels)
    camera = cv2.VideoCapture(arguments.camera)
    if not camera.isOpened():
        raise RuntimeError(f"打不開相機 {arguments.camera}，試試看 --camera 1")

    fps = None
    last_frame_time = time.perf_counter()
    recorder = None
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("讀不到相機畫面")
            frame = cv2.flip(frame, 1)
            if arguments.record:
                if recorder is None:
                    recorder = open_recorder(arguments.record, camera, frame.shape)
                recorder.write(frame)
            x, y, side = fixed_box(frame.shape, arguments.box)

            start = time.perf_counter()
            prediction = recognizer.predict(frame[y : y + side, x : x + side])
            inference_ms = (time.perf_counter() - start) * 1000
            label = stabilizer.update(prediction)

            cv2.rectangle(frame, (x, y), (x + side, y + side), BOX_COLOR, 3)
            draw_text(frame, label_name(label), (x + 10, y + 60), 2.0)
            if arguments.debug:
                now = time.perf_counter()
                current_fps = 1 / max(now - last_frame_time, 1e-6)
                last_frame_time = now
                fps = current_fps if fps is None else FPS_SMOOTHING * fps + (1 - FPS_SMOOTHING) * current_fps
                ranking = prediction.probabilities.argsort()[::-1][:TOP_K]
                lines = [f"{label_name(recognizer.labels[i])} {prediction.probabilities[i]:.2f}"
                         for i in ranking]
                lines += [f"{inference_ms:.1f} ms", f"{fps:.0f} FPS"]
                for row, line in enumerate(lines):
                    draw_text(frame, line, (x + side + 15, y + 30 + row * 32), 0.8)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if recorder is not None:
            recorder.release()
            print(f"已錄影：{arguments.record}")
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
