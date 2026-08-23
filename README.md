# Fire-Smoke-YOLOv8n

這是我為火災安全專題訓練的 AI 模型，可以在圖片中找出煙霧和火焰。我使用 YOLOv8n 和 D-Fire 數據集進行訓練，並把模型轉成 ONNX 格式，方便在不同裝置上測試。

## 模型資料

- 作者：GDRGX5
- 類別：`smoke`、`fire`
- 類別編號：`0 = smoke`、`1 = fire`
- 輸入大小：640 × 640
- 模型格式：ONNX

模型位置：`models/fire_smoke_yolov8n.onnx`

## 如何試用

先安裝 Python 套件：

```bash
pip install -r requirements.txt
```

使用圖片測試：

```bash
python scripts/infer.py path/to/image.jpg --output outputs/result.jpg
```

程式會顯示偵測結果，並把畫有方框的圖片儲存在指定位置。

## 訓練結果

| 指標 | 結果 |
|---|---:|
| Precision | 0.7918 |
| Recall | 0.7258 |
| mAP50 | 0.7849 |
| mAP50–95 | 0.4648 |

這些是 validation results，並不是獨立測試集的成績。

## 數據來源

模型使用 [D-Fire Dataset](https://github.com/gaia-solutions-on-demand/DFireDataset) 訓練。D-Fire 採用 CC0 1.0，相關論文和第三方授權資料記錄在 `THIRD_PARTY_NOTICES.md`。

數據集沒有上傳到這個 repository。

## 注意

這是學生 STEM／AI 作品，並不是正式消防設備。模型可能出現誤報或漏報，不可代替煙霧感應器或火警系統。

## License

本項目採用 AGPL-3.0 授權。詳細模型資料可查看 `MODEL_CARD.md`。
