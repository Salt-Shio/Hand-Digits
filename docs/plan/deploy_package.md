# 部署包（deploy_package）

狀態：完成

## 要回答的問題

把 baseline 包成一個資料夾交給組員串接。組員拿到這個資料夾，不需要這個專案的其他程式、不需要 torch，就能：

- 在程式裡呼叫：丟一張框裡的影像，拿到數字 0 到 8 或「無」。
- 接上相機，直接看即時辨識的結果。

## 做法

### 部署包：專案根目錄的 `deploy/`

| 檔案 | 內容 |
|---|---|
| `README.md` | 給組員看的：安裝、執行、怎麼在程式裡呼叫、輸入輸出的格式 |
| `requirements.txt` | 只有 opencv-python、numpy、onnxruntime |
| `model.onnx` | 模型。輸入是框裡影像縮好的 RGB uint8，正規化做在模型裡面，組員不用知道 ImageNet 的平均值 |
| `model.json` | 類別名稱、輸入大小、來自哪一次訓練 |
| `recognizer.py` | 給組員 import 的介面，見下面 |
| `live.py` | 相機即時辨識 |
| `predict_photos.py` | 辨識資料夾裡的照片，從現在的 `hand_digits/deploy/` 搬過來 |

`recognizer.py` 提供兩樣東西：

- `DigitRecognizer`：讀 `model.onnx` 和 `model.json`。`predict(影像)` 吃框裡的 BGR 影像（opencv 讀進來的格式），回傳數字（0 到 8，無手勢是 `None`）、機率、每一類的機率。onnxruntime 用單執行緒，留其他核給右手模型和遊戲。
- `Stabilizer`：把逐幀結果穩定下來。取最近 5 幀的機率平均，最高那類到 0.7 才換成新結果，不到就維持上一個結果。這兩個數字可以在建立時改。

`live.py`：

- 用法：`python live.py [--camera 0] [--box 0.6] [--debug] [--record 影片.mp4]`
- 畫面左右翻轉成鏡子，左手出現在畫面左邊。正方形固定框放在左半邊中間，邊長預設是畫面高度的 0.6 倍。畫面上顯示穩定後的結果。
- `--debug` 會多顯示這一幀的前三名和機率、推論時間、FPS。
- `--record 影片.mp4` 把相機畫面錄下來。一手拿相機一手比手勢時按不了鍵盤，錄下來之後再逐幀看哪裡認錯。（實作中加的）

### 專案這邊跟著改的

- 現在的 `hand_digits/deploy/` 拿掉。`export.py` 搬到 `hand_digits/train/`，改成把正規化包進模型再匯出，另外寫 `model.json`。
- `export.py` 加 `--publish`：把這次的 `model.onnx`、`model.json` 複製進 `deploy/`。換模型就是重跑這一步。
- 訓練這邊的正規化跟 `model.onnx` 裡的是同一份數字，匯出時比對 ONNX 和 PyTorch 的輸出，差太多就報錯，不會兩邊不一致。
- `deploy/` 進 git，`model.onnx`（約 6 MB）也一起進，組員拿到就是完整的。
- 改 `workflow.md` 的資料夾表和訓練流程。

## 怎麼量、多少算通過

這個 plan 只做部署包，準確率怎麼量之後另外談。做完的條件：

- `deploy/` 複製到專案外的資料夾，只裝 `requirements.txt`，`live.py` 和 `predict_photos.py` 都能跑。
- `predict_photos.py` 對 `data/my_hands/` 的結果跟 baseline 的 record 一樣。
- 你接上相機跑 `live.py`，看得到辨識結果。
