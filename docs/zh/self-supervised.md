# 自监督波形特征

在源码目录执行 `pip install -e ".[dl]"`。完成事件检测、特征提取和过滤后，检查基线与事件边界。编码器按 `analysis.filtered_df` 的行顺序读取去噪波形。

## 加载官方权重

```python
from poremind import PoreMindWaveformEncoder

encoder = PoreMindWaveformEncoder.from_pretrained("ResidualConv1DAE", latent_dim=32)
cols = analysis.add_embeddings(encoder)
analysis.do_pca(feature_cols=cols)
```

默认模型沿用比较实验的三层残差块配置。每个事件会新增 `AE_1` 到 `AE_32`。再次使用同一前缀会替换旧列，传入 `prefix="second"` 可保留两组特征。重新过滤后需要再次提取。

66 组权重使用相同的输入设置，每侧扩展一个采样点，按阻断比例归一化，插值至 100 点。用 `PoreMindWaveformEncoder.list_pretrained()` 查看全部配置。可直接传入完整编号，例如 `"ResidualConv1DAE/latent32_b5"`。源码目录优先使用本地权重，安装包首次使用时从 GitHub 按需下载，缓存到 `~/.cache/poremind/models/v1`。离线环境可直接 `load(目录)`。默认自动选择设备，可指定 `device="cpu"`。

## 在自己的数据上训练和微调

```python
encoder = PoreMindWaveformEncoder("Conv1DAE", latent_dim=16)
encoder.fit(analysis, epochs=100, groups=analysis.filtered_df["sample_id"])
encoder.save("runs/my_encoder")

adapted = PoreMindWaveformEncoder.load("runs/my_encoder")
adapted.finetune(analysis, epochs=20, lr=1e-4)
adapted.save("runs/adapted")
cols = analysis.add_embeddings(adapted)
```

`fit` 从随机权重开始，`finetune` 从当前权重继续训练，两者均以重构均方误差为目标，无需标签。微调官方权重时直接对 `from_pretrained` 返回的对象调用 `finetune`。模型保留验证误差最低的轮次。可用 `encoder.history`、`encoder.reconstruct(analysis)` 和 `encoder.reconstruction_error(analysis)` 检查训练效果。

按样本划分至少需要两个独立组。省略 `groups` 时随机划分事件。多来源联合训练可传入 `dataset_ids` 并设置 `balanced_sampling=True`。请提前留出独立测试样本，避免参与预训练或微调。这里的分组只控制重构训练，下游事件级交叉验证仍可能高估泛化能力。

## 分类与预测

```python
hand = ["duration_s", "blockade_ratio", "segment_std", "segment_skew", "segment_kurt"]
package = analysis.build_best_model(feature_cols=hand + cols, cv=5)
other, predictions = analysis.classify_new_samples(new_sample_paths)
```

分类需要标签和足够的每类事件数。仅使用自监督特征时传入 `feature_cols=cols`。分类器保留训练时的编码器快照。微调后要使用新权重预测，请重新提取特征并训练分类器。

在本地 UI 完成过滤后，展开 **Self-supervised learning**。选择官方模型、本地目录或从头训练。填写新目录名可将权重保存到 `ui_exports/encoders`。提取后可为降维和传统分类选择人工特征、自监督特征或两者组合。
