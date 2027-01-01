# 工作流程

左手數字模型怎麼開發：一個實驗怎麼進行，每份文件、每個資料夾放什麼。開工先讀這份。

目標：在 Raspberry Pi 5 上，把固定框裡的左手影像辨識成數字 0 到 8，框裡沒有手勢時回報「無」。

## 先看哪份

1. [system_design.md](system_design.md)：目前定案的做法。
2. [TODO.md](TODO.md)：現在做到哪、還沒定的。
3. [plan/README.md](plan/README.md)：有哪些實驗，各在回答什麼。

## 一個實驗怎麼進行

1. 提出：在 `plan/` 寫這個實驗要回答什麼問題、怎麼做、怎麼量、多少算通過，再到 `plan/README.md` 加一行。
2. 討論：跟使用者談 plan，使用者同意才開始跑。
3. 跑：輸出放 `runs/{實驗}/`。
4. 記錄：在 `record/` 用同一個檔名寫量到的數字，附日期和條件。
5. 收尾：設計因此改變，就更新 `system_design.md`，再改 `plan/README.md` 的狀態。使用者確認做完才算完成。

- 通過標準在跑之前定，不因為結果改。看了結果才改的，在 plan 寫明原本怎麼定、看到什麼、改成什麼、為什麼。
- 結果不如預期也寫 record。證明某個做法不行的數字一樣要留。
- 做到一半想到跟這個實驗無關的事，不做，寫進 TODO。

## 文件

位置都相對於 `docs/`。

| 文件 | 位置 | 放什麼 | 不放 |
|---|---|---|---|
| workflow | `workflow.md`（本文件） | 流程、文件和資料夾的職責 | 現況、決定 |
| 系統架構 | `system_design.md` | 定案的做法：類別對應、裁切方式、模型的輸入輸出、在 Pi 上怎麼跑。每項附理由，連到支持它的 record | 還在試的做法 |
| TODO | `TODO.md` | 現在做到哪、之後要做的、還沒定的 | 決定、理由、做完的項目 |
| 實驗索引 | `plan/README.md` | 每個實驗一行：在回答什麼、狀態、連到 plan 和 record | 實驗內容 |
| plan | `plan/{實驗}.md` | 一個實驗一份：要回答的問題、做法、通過標準 | 量到的數字 |
| record | `record/{實驗}.md` | 量到的數字，附日期和條件 | 過程 |
| 遊戲架構圖 | `architecture.html`、`architecture.drawio` | 整個遊戲的架構，說明左手模型在哪裡、交出什麼 | 左手模型的細節 |

- 資料夾名、檔名都用英文，內文用中文。

plan 的固定段落：

```markdown
# {實驗}

狀態：{討論中 / 進行中 / 完成 / 放棄}

## 要回答的問題
## 做法
## 怎麼量、多少算通過
```

record 的固定段落，量過好幾次就一次一個 `##`，由舊到新：

```markdown
# {實驗}

## {這次量什麼}（{日期}）
### 條件
### 結果
### 說明
```

- 條件寫到別人照著能重跑：commit、用的資料、參數。

## 程式和資料

| 資料夾 | 放什麼 | 進 git |
|---|---|---|
| `hand_digits/` | 程式。共用的放這層，例如類別對應 `gestures.py` | 是 |
| `hand_digits/data/` | 資料：下載、整理樣本清單、從照片裁視窗、資料增強、預覽 | 是 |
| `hand_digits/train/` | 模型、訓練、評估、匯出 ONNX 與量速度、用相機錄影考試（`live_exam.py`） | 是 |
| `deploy/` | 部署包，整包交給組員串接：辨識介面、相機即時辨識、模型檔。只用 opencv、numpy、onnxruntime，不 import `hand_digits` | 是，模型檔也進 |
| `eda/` | 看資料用的 notebook，呼叫 `hand_digits` 的函式，不另外寫一套 | 是 |
| `data/hagrid/` | `download.py` 下載的 HaGRIDv2 照片和標註 | 否 |
| `data/samples/` | `prepare.py` 產生的樣本清單：照片路徑、視窗中心與邊長、標籤。不存像素 | 否 |
| `data/live/` | `live.py --record` 錄的影片和裁好的框內畫面（`{考題}_crops.npy`），只拿來考試，不拿來訓練 | 否 |
| `runs/` | 訓練和評估的輸出，一次執行一個資料夾，裡面存一份當次的設定 | 只進 json、csv，和換進 `deploy/` 那個模型的 `best.pt` |

- 新功能對不上現有的資料夾時，再在 `hand_digits/` 底下開一個。
- 一次訓練的流程：`python -m hand_digits.train.train --experiment {實驗}`，再對產生的 `runs/{實驗}/{時間}/` 跑 `hand_digits.train.evaluate`、`hand_digits.train.export`、`hand_digits.train.live_exam`。要換部署包的模型，export 加 `--publish`。
- 執行環境：conda 環境 `yolo`（`D:\miniconda3\envs\yolo\python.exe`）。notebook 的 kernel 也選它。
- 從專案根目錄用 `-m` 執行，例如 `python -m hand_digits.data.prepare`。
- `data/` 不進 git，`runs/` 只進上面列的檔案，要留的數字一定寫進 record。
- 用 `--publish` 換部署模型時，在 `.gitignore` 把新 run 的 `best.pt` 放開。
- 套件：訓練端是根目錄的 `requirements.txt`（torch 另外裝），部署端是 `deploy/requirements.txt`。
