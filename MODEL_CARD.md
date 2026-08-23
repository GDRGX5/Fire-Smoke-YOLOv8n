# Model Card: Fire-Smoke-YOLOv8n

## 概要

`Fire-Smoke-YOLOv8n` 是一個兩類物件偵測模型。它從 Ultralytics `yolov8n.pt` 開始，在 D-Fire 上微調，用於辨識影像中的煙霧與火焰位置。

此版本主要用於學生作品集、模型研究、離線示範及進一步測試。它並未取得任何消防、電氣、醫療或生命安全認證。

## 模型細節

- 任務：object detection
- 基礎模型：Ultralytics YOLOv8n
- 類別順序：`0 = smoke`、`1 = fire`
- 輸入尺寸：640 × 640
- 公開權重格式：ONNX，opset 19
- ONNX exporter：Ultralytics 8.3.243
- 訓練日期（由原始模型 metadata 記錄）：2026-01-01
- 開發者／整理者：GDRGX5
- 授權：AGPL-3.0-only；第三方內容另見 `THIRD_PARTY_NOTICES.md`

## 數據

本 checkpoint 的原始 `args.yaml` 只指向 D-Fire。雖然原本工作資料夾亦有 Indoor Fire Smoke 數據，但沒有證據顯示這個 checkpoint 使用過它，因此不把它列作訓練來源。

D-Fire 官方 repository：<https://github.com/gaia-solutions-on-demand/DFireDataset>

D-Fire 官方把數據發布為 CC0 1.0。為尊重原作者並協助研究重現，使用本模型時仍應引用官方 repository 及其論文。

## 訓練程序

- 預訓練起點：`yolov8n.pt`
- 要求 epochs：300
- 實際訓練記錄：275 epochs
- Early stopping patience：50
- Batch size：16
- Image size：640
- Optimizer：Ultralytics `auto`
- Seed：0
- Deterministic：true
- AMP：true
- 訓練裝置：單一 GPU（原設定 `device=0`）

## 評估

最佳記錄位於 epoch 225：precision 0.7918、recall 0.7258、mAP50 0.7849、mAP50–95 0.4648。

重要限制：原數據設定把 D-Fire `test/images` 用作 validation，亦由 early stopping 參考。這不是與模型選擇完全分離的獨立 test set，所以上述數字只標示為 validation results。

## 合適用途

- STEM／AI 學習與作品展示
- 離線影片或圖片分析原型
- Raspberry Pi 或其他 edge device 的研究起點
- 在新的、獨立數據上作基準測試

## 不合適用途

- 作為唯一火警、撤離或緊急應變依據
- 聲稱符合消防法規或安全認證
- 未經獨立測試便部署到高風險環境
- 監控他人或侵犯私隱的用途
- 以 validation 指標宣稱真實世界準確率

## 已知限制與風險

- 日落、燈光、反光、霧氣、雲及紅色物件可能造成誤報。
- 微弱煙霧、小火、遮擋、低光、低解析度或鏡頭污漬可能造成漏報。
- 數據分布與香港的住宅、學校或工業現場未必相同。
- 沒有獨立 test split、現場消防測試、偏差分析或校準報告。
- 視訊部署仍需要時間平滑、可靠感應器、故障處理、人工覆核及正式安全程序。

## 發布前完成的清理

- 移除 ONNX metadata 內的 Windows 使用者名稱和絕對數據路徑。
- 不發布可執行 pickle 格式的 `.pt` checkpoint。
- 不發布數據集、訓練 cache、完整 `runs/` 或重複備份。
- 提供 SHA-256 供完整性檢查。

## 建議的後續評估

建立一個從未參與訓練或 early stopping 的獨立測試集，至少包含：smoke-only、fire-only、fire-and-smoke、negative scenes、低光、強光、反光、霧氣及香港本地場景。除 mAP 外，亦應按情境報告 false alarm rate、miss rate、延遲與硬件效能。

