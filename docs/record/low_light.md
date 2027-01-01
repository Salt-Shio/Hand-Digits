# 暗光增強（low_light）

## 第一次訓練（2027-01-01）

### 條件

- 程式：commit `4bf0e50` 之後改的 `hand_digits/data/augment.py`（尚未 commit）。亮度範圍 0.4 到 1.3，背光 30% 的樣本、手附近乘 0.4 到 0.8、半徑是手框長邊的 0.6 倍。其他增強和 baseline 一樣。
- 訓練：`python -m hand_digits.train.train --experiment low_light`，設定同 baseline（30 個 epoch、AdamW 1e-3、batch 128、輸入 128）。run 是 `runs/low_light/20270101-163906/`，最好的是第 28 個 epoch。
- 考題：`python -m hand_digits.train.live_exam`，畫面在 `data/live/backlit_crops.npy`、`data/live/bright_crops.npy`，分段寫在 `live_exam.py` 的 `EXAMS`。
- `deploy/` 沒有換，還是 baseline 的模型。

### 結果

| 考題 | baseline | low_light | 通過標準 | 結果 |
|---|---|---|---|---|
| 背光的 0（910 幀） | 0.408 | 0.596 | 0.80 | 沒過 |
| 背光的 1（130 幀） | 1.000 | 1.000 | 0.95 | 過 |
| 亮光的 0（655 幀） | 0.988 | 0.995 | 0.95 | 過 |
| HaGRID test 平均每類召回率 | 0.991 | 0.991 | 0.985 | 過 |

背光的 0 認錯成什麼：

| | 1 | none | 7 | 5 |
|---|---|---|---|---|
| baseline | 437 | 89 | 11 | 2 |
| low_light | 132 | 230 | 6 | 0 |

背光的 0 分段看：

| 幀 | 拳頭在框裡 | baseline | low_light |
|---|---|---|---|
| 345 到 584 | 最小，露出一截前臂 | 0.00 | 0.15 |
| 615 到 784 | 填滿框 | 0.94 | 1.00 |
| 815 到 1234 | 偏小，有移動 | 0.39 | 0.65 |
| 1455 到 1534 | 中等 | 0.59 | 0.82 |

其他：val 平均每類召回率 0.9923（baseline 0.9924）。test 每類召回率最低的是 2：0.981。ONNX 6.4 MB，PC CPU 單執行緒中位數 0.66 ms。

### 說明

- 暗光增強有效，但不夠：0 被認成 1 從 437 幀降到 132 幀，但被認成 none 從 89 幀升到 230 幀。
- 剩下的錯集中在拳頭最小的那一段（0.15）。拳頭填滿框的那一段已經全對，所以剩下的問題主要是手太小，不是光線。
- 亮光和 HaGRID 都沒有變差。
- 之後用 0 到 8 的相機考題重考，4、6、8 比 baseline 差，平均 0.895（baseline 0.943），見 `record/small_hand.md`。
