# Fire-Smoke-YOLOv8n

以 YOLOv8n 為基礎、使用 D-Fire 數據集微調的火焰與煙霧物件偵測模型。這個 repository 是整理後的作品集版本，只包含經清理的 ONNX 權重、可重現的訓練設定、推論範例及來源說明。

> **安全提醒：** 這是學生 STEM／AI 作品及研究原型，並非經認證的消防警報器。它可能漏報、誤報或受光線、鏡頭角度與場景影響，不可取代煙霧感應器、火警系統或緊急服務。

English summary: A YOLOv8n object detector fine-tuned on D-Fire for smoke and fire detection. This is an educational prototype, not a certified life-safety device.

## 模型資料

| 項目 | 內容 |
|---|---|
| 作者／整理者 | GDRGX5 |
| 架構 | Ultralytics YOLOv8n detection |
| 輸入 | `1 × 3 × 640 × 640` RGB image tensor |
| 輸出 | `1 × 6 × 8400` raw detections |
| 類別 | `0 = smoke`、`1 = fire` |
| 訓練數據 | D-Fire |
| 公開格式 | ONNX |
| 授權 | AGPL-3.0-only；另見第三方聲明 |

模型放在 `models/fire_smoke_yolov8n.onnx`。`SHA256SUMS` 可用來確認檔案在下載或傳送後沒有改變。

## 快速試用

需要 Python 3.10 或以上版本。

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
python scripts/infer.py path/to/image.jpg --output outputs/result.jpg
```

程式會把偵測結果以 JSON 印在終端，若指定 `--output`，亦會輸出畫有偵測框的圖片。可使用 `--confidence 0.25` 和 `--iou 0.45` 調整門檻。

## 本機驗證結果

原始訓練記錄中的最佳一列位於 epoch 225：

| 指標 | 數值 |
|---|---:|
| Precision | 0.7918 |
| Recall | 0.7258 |
| mAP50 | 0.7849 |
| mAP50–95 | 0.4648 |

原訓練設定把 D-Fire 的 `test/images` 指定為 validation split，而且 early stopping 亦參考這個 split。因此上表只能稱為 **validation results**，不是獨立測試集成績，也不應解讀為真實消防環境的可靠度。

## 重現訓練

1. 從 [D-Fire 官方 repository](https://github.com/gaia-solutions-on-demand/DFireDataset) 取得數據，並遵守其 CC0 1.0 聲明。
2. 複製 `configs/dfire.example.yaml`，把 `path` 改成你本機的 D-Fire 位置。
3. 安裝訓練套件並執行：

```bash
pip install -r requirements-training.txt
python scripts/train.py --data path/to/dfire.yaml --device 0
```

公開版腳本沒有電腦使用者名稱、絕對路徑或 API key。完整的原始訓練參數摘要位於 `training/training_summary.yaml`。

## Repository 內容

```text
Fire-Smoke-YOLOv8n/
├── configs/dfire.example.yaml
├── models/fire_smoke_yolov8n.onnx
├── scripts/export.py
├── scripts/infer.py
├── scripts/train.py
├── training/training_summary.yaml
├── LICENSE
├── MODEL_CARD.md
├── README.md
├── SHA256SUMS
└── THIRD_PARTY_NOTICES.md
```

以下內容刻意不收錄：D-Fire 圖片與標籤、`last.pt`、原始 `best.pt`、基礎 `yolov8n.pt`、整個 `runs/` 資料夾，以及未用於這個 checkpoint 的 Indoor Fire Smoke 資料集。

## 授權及引用

這個模型以 Ultralytics YOLOv8n 權重微調。Ultralytics 官方把 YOLOv8 模型提供於 AGPL-3.0 或 Enterprise 授權下；本公開版本採用 `AGPL-3.0-only`。數據來源、論文及第三方授權詳見 `THIRD_PARTY_NOTICES.md`。

如果你不能符合 AGPL-3.0 的開源要求，請先向合資格人士查詢並考慮 Ultralytics Enterprise License。本 repository 的說明不是法律意見。
