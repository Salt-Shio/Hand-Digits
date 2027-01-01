# 左手數字辨識

把固定框裡的左手影像辨識成數字 0 到 8，框裡沒有手勢時回傳 `None`。遊戲裡用左手比，模型本身左右手都認得。

https://github.com/user-attachments/assets/0e733c3e-b375-47b3-8597-9d5774989b7d

只需要 opencv、numpy、onnxruntime，不需要 torch。

## 安裝

```bash
pip install -r requirements.txt
```

需要 Python 3.10 以上。這份只在 Windows PC 上測過，Raspberry Pi 5 還沒測。

在乾淨的虛擬環境裡只裝 `requirements.txt` 測過，版本如下：

| 套件 | 版本 |
|---|---|
| Python | 3.10.19 |
| numpy | 2.2.6 |
| opencv-python | 5.1.0.95 |
| onnxruntime | 1.23.2 |

`live.py` 要開視窗，所以裝的必須是 `opencv-python`，不能換成 `opencv-python-headless`。只在程式裡呼叫 `DigitRecognizer`、不開視窗的話，用 headless 版也可以。

## 先看效果

接上 USB 相機：

```bash
python live.py
```

- 畫面會左右翻轉成鏡子。把左手放進畫面左半邊的方框裡比數字，框的左上角會顯示結果。
- 按 `q` 或 `Esc` 離開。
- `--camera 1`：有多台相機時換一台。
- `--box 0.5`：框的邊長是畫面高度的幾倍，預設 0.6。
- `--debug`：多顯示這一幀的前三名和機率、推論時間、FPS。
- `--record test.mp4`：把相機畫面錄成影片（翻轉後、沒畫框和文字），比手勢時不用碰鍵盤，之後可以拿影片逐幀重跑。檔名用英文路徑。

用照片檢查比法：檔名取成答案（例如 `6.jpg`，沒有手勢是 `none.jpg`），整張照片當成框。

```bash
python predict_photos.py 照片資料夾 --output predictions.png
```

## 在程式裡用

```python
import cv2
from recognizer import DigitRecognizer, Stabilizer

recognizer = DigitRecognizer()
stabilizer = Stabilizer(recognizer.labels)

camera = cv2.VideoCapture(0)
while True:
    ok, frame = camera.read()
    if not ok:
        break
    box = frame[y : y + side, x : x + side]  # 固定框裡的影像，x、y、side 由遊戲決定
    prediction = recognizer.predict(box)       # 這一幀的結果
    digit = stabilizer.update(prediction)      # 穩定後的結果：0 到 8 或 None
```

### 輸入

`predict(box)` 的 `box` 是固定框裡的影像，格式就是 opencv 讀進來的 BGR uint8 `(高, 寬, 3)`。

- 框要是正方形。不是正方形時，程式會把短邊兩側複製邊緣像素補成正方形，手看起來就變小了。
- 手要盡量填滿框，手大約佔框的 7 成最好。手在框裡太小會認錯。
- 大小不用自己縮，程式會縮成模型要的 128×128。

### 輸出

`predict` 回傳 `Prediction`：

| 欄位 | 內容 |
|---|---|
| `label` | 0 到 8，沒有手勢是 `None` |
| `probability` | `label` 的機率 |
| `probabilities` | 每一類的機率，順序同 `recognizer.labels`，也就是 `[0, 1, ..., 8, None]` |

逐幀的結果在換手勢的過程中會跳動，遊戲要用的數字建議拿 `Stabilizer` 的結果：

- 取最近 `window` 幀的機率平均，最高那一類到 `threshold` 才換成它，不到就維持上一個結果。
- 預設 `Stabilizer(recognizer.labels, window=5, threshold=0.7)`。在 30 FPS 下，換手勢後大約 0.1 秒會跟上。
- 一開始是 `None`。`reset()` 清掉歷史，回到 `None`。

### 速度

`DigitRecognizer(threads=1)` 預設只用一個 CPU 執行緒，其他核留給右手模型和遊戲。在 PC（AMD Ryzen）上一張約 0.75 ms，Pi 5 還沒量。

## 手勢

台灣的數字比法。6 要手背朝相機，見下面的已知限制。

| 數字 | 比法 |
|---|---|
| 0 | 握拳 |
| 1 | 食指 |
| 2 | 食指、中指 |
| 3 | 食指、中指、無名指 |
| 4 | 拇指以外四指 |
| 5 | 五指張開 |
| 6 | 拇指、小指 |
| 7 | 拇指、食指 |
| 8 | 拇指、食指、中指 |

## 已知限制

用相機錄影實測的結果（一個人、一台相機、室內）：

- **0 和 1 容易搞混**：背光、拳頭偏小時，0 常被認成 1，只認對 41%。拳頭填滿框、光線充足時是 99%。
- **6 要手背朝相機**：掌心朝相機時容易被認成 1，認對率 86%。手背朝相機就幾乎全對。

## 檔案

| 檔案 | 內容 |
|---|---|
| `recognizer.py` | `DigitRecognizer`、`Stabilizer` |
| `live.py` | 相機即時辨識 |
| `predict_photos.py` | 辨識資料夾裡的照片 |
| `model.onnx` | 模型。輸入 RGB uint8 `(1, 128, 128, 3)`，正規化做在模型裡，輸出 10 類的 logits |
| `model.json` | 模型的輸入格式、每個輸出代表的數字 |

換模型時 `model.onnx` 和 `model.json` 會一起換，程式不用改。

## 訓練資料

模型是用 [HaGRIDv2](https://github.com/hukenovs/hagrid) 訓練的。HaGRID 的授權是改過的 Creative Commons 授權，論文寫的是限非商業研究使用，詳細條款見該 repo 的 `license/` 資料夾。
