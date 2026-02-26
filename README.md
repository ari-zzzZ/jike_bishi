# jike_bishi

二分类预测项目（用户是否会在首次播放后 1 个月内复播）。

## 目录
- `src/feature_engineering.py`: 特征工程
- `src/train.py`: 分组交叉验证训练（按 `uid` 分组）
- `src/main.py`: 训练 + 生成 `result.csv` + 保存模型工件
- `src/inference.py`: 读取工件后对 `test.csv` 推理

## 运行方式
1. 训练并生成提交文件：

```bash
python src/main.py
```

2. 仅推理（基于已保存工件）：

```bash
python src/inference.py --data-dir data --artifact-dir artifacts --output result.csv
```

## 输出
- `result.csv`（格式：`id,label`）
- `artifacts/lgbm_models.pkl`
- `artifacts/preprocess.pkl`
