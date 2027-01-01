# 左手數字辨識

把固定框裡的左手影像辨識成數字 0 到 8，框裡沒有手勢時回報「無」。這是體感遊戲的一部分，模型要在 Raspberry Pi 5 上跟右手模型和遊戲一起跑，所以用的是小模型（MobileNetV3-Small，輸入 128×128）。


https://github.com/user-attachments/assets/0e733c3e-b375-47b3-8597-9d5774989b7d


- **要串接模型的**：只看 [`deploy/`](deploy/)。這個資料夾可以單獨複製出去用，只需要 opencv、numpy、onnxruntime，說明在 [`deploy/README.md`](deploy/README.md)。
- **要訓練模型的**：看下面和 [`docs/workflow.md`](docs/workflow.md)。

## 資料夾

| 資料夾 | 內容 |
|---|---|
| `deploy/` | 部署包：辨識介面、相機即時辨識、模型檔 |
| `hand_digits/` | 訓練端的程式：下載資料、整理樣本、資料增強、訓練、評估、匯出 ONNX |
| `eda/` | 看資料用的 notebook |
| `docs/` | 工作流程、實驗的 plan 和 record、遊戲架構圖 |
| `runs/` | 每次訓練的設定和量到的數字。權重只放部署中那個模型的 `best.pt` |

`data/`（HaGRID 照片、樣本清單、相機錄影）不在 repo 裡，要自己下載產生。

## 訓練端安裝

需要 Python 3.10 以上。

1. 照 [pytorch.org](https://pytorch.org/get-started/locally/) 依顯卡的 CUDA 版本裝 torch 和 torchvision。
2. 裝其他套件：

   ```bash
   pip install -r requirements.txt
   ```

開發時用的版本：

| 套件 | 版本 |
|---|---|
| Python | 3.10.19 |
| torch | 2.11.0.dev20260215+cu128 |
| torchvision | 0.26.0.dev20260215+cu128 |
| numpy | 2.2.6 |
| opencv-python | 4.13.0.92 |
| matplotlib | 3.10.8 |
| onnxruntime | 1.23.2 |
| onnx | 1.21.0 |
| onnxscript | 0.7.0 |
| ultralytics-thop | 2.0.18 |

開發時的顯卡是 RTX 5070，torch 用的是 nightly 版。還沒有用穩定版重跑過。

## 訓練流程

都從專案根目錄執行。

```bash
python -m hand_digits.data.download      # 下載 HaGRIDv2 的照片和標註到 data/hagrid/
python -m hand_digits.data.prepare       # 產生樣本清單到 data/samples/
python -m hand_digits.train.train --experiment baseline
python -m hand_digits.train.evaluate runs/baseline/{時間}
python -m hand_digits.train.export runs/baseline/{時間}             # 加 --publish 會換掉 deploy/ 的模型
```

每次訓練的輸出在 `runs/{實驗}/{時間}/`。`python -m hand_digits.train.live_exam runs/{實驗}/{時間}` 會用相機錄影考模型，錄影不在 repo 裡，要先用 `deploy/live.py --record` 錄，再改 `live_exam.py` 的分段。實驗的目的和結果記在 [`docs/plan/`](docs/plan/README.md) 和 `docs/record/`。

## 訓練資料

模型是用 [HaGRIDv2](https://github.com/hukenovs/hagrid) 訓練的。HaGRID 的授權是改過的 Creative Commons 授權，論文寫的是限非商業研究使用，詳細條款見該 repo 的 `license/` 資料夾。
