# TODO

## 現在做到哪

- baseline 完成：MobileNetV3-Small、輸入 128，test 平均每類召回率 0.991。
- 部署包完成：`deploy/` 可以整包交給組員串接，也能接相機即時辨識。相機實測時，光線充足、手填滿框就認得穩。

## 之後要做的

- 補寫資料準備的 plan 和 record。
- 寫 `system_design.md`：類別對應、視窗怎麼裁、資料增強、模型的輸入輸出、部署包。
- 有 Pi 5 之後，量部署包在 Pi 上的速度，目標是單核每張 10 ms 以內。

## 還沒定

- 遊戲裡相機和光線的擺法。baseline 在使用者錄的 0 到 8 影片上平均 0.94，弱點是 4 被認成 3（0.79）、0（0.86）、直立的 6 被認成 1（0.86），背光的小拳頭會被認成 1（見 `record/small_hand.md`、`record/deploy_package.md`）。
- 改善方向還沒定。暗光增強、放寬縮放都試過，會把 4、6、8 改壞（`record/low_light.md`、`record/small_hand.md`）。之後的實驗都要用 `live_exam.py` 的 0 到 8 考題檢查。

## 訓練後要檢查的

- 6（`call`）的訓練圖幾乎都有臉，模型可能靠臉而不是手指認 6。
