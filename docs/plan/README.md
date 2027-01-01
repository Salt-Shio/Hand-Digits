# 實驗

| 實驗 | 在回答什麼 | 狀態 | 結果 |
|---|---|---|---|
| [baseline](baseline.md) | 能放上 Pi 5 的現成小模型，在 HaGRID 上多準、多快 | 完成 | [test 平均每類召回率 0.991，PC CPU 0.63 ms](../record/baseline.md) |
| [部署包](deploy_package.md) | 把模型包成組員能直接串接、能接相機即時辨識的資料夾 | 完成 | [獨立 venv 可執行，照片結果與 baseline 一致，PC CPU 0.75 ms](../record/deploy_package.md) |
| [暗光增強](low_light.md) | 加暗光和背光的增強，背光下的小拳頭能不能認成 0 | 放棄 | [背光的 0 從 0.41 升到 0.60，沒達到 0.80。0 到 8 考題平均從 0.94 降到 0.90](../record/low_light.md) |
| [小手增強](small_hand.md) | 訓練時讓手變小，框裡偏小的拳頭能不能認成 0 | 放棄 | [背光的 0 升到 0.98，但 0 到 8 考題平均從 0.94 降到 0.78，4、6、8 變差](../record/small_hand.md) |
