# 模型说明

| 文件 | 说明 |
|---|---|
| `jujube_yolov8n_best.pt` | 在 `果子数据集` 上训练的 YOLOv8n 单类别（`jujube`）检测权重，实时检测默认使用 |

## 训练指标（`fruit_tuned`，第 44 轮）

| 指标 | 数值 |
|---|---|
| Precision | 0.80642 |
| Recall | 0.85965 |
| mAP50 | 0.88295 |
| mAP50-95 | 0.51906 |

训练曲线、混淆矩阵等见 `docs/images/`，完整训练结果见 Release `training-results-v1.zip`。

## 备注

- 该权重由 `训练果子模型.py` 从 `yolov8n.pt` 微调得到；`yolov8n.pt` 不随仓库提交，训练脚本会自动下载。
- 指标来自当前验证划分，仅作参考，不能代替现场识别率、漏检率测试。
- 权重与代码同样受 AGPL-3.0 约束（见根目录 `LICENSE`）。
