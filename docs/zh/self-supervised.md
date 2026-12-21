# 事件波形的自监督学习

自编码器将一段电流波形压缩成一组数值，再根据这些数值重构原始波形。训练过程无需类别标签。每个事件对应的这组数值称为嵌入向量（embedding），既可用于比较波形形态，也可与驻留时间、阻断比等特征一起用于分类。

## 提取波形特征

在 PoreMind 源码目录运行 `pip install -e ".[dl]"`，安装深度学习所需的依赖。以下示例假设你已完成[事件检测和过滤](../workflow.md)，并检查过基线和事件边界。

```python
from poremind import PoreMindWaveformEncoder

encoder = PoreMindWaveformEncoder.from_pretrained("ResidualConv1DAE", latent_dim=32)
cols = analysis.add_embeddings(encoder)
analysis.do_pca(feature_cols=cols)
```

默认的 `ResidualConv1DAE` 包含三个残差块，将每个事件的波形编码为一个 32 维向量。`add_embeddings` 会在 `analysis.filtered_df` 中添加 `AE_1` 至 `AE_32` 共 32 列，并返回这些列名。示例中的 PCA 只使用这 32 列。

使用相同的前缀会替换上一次提取的特征。若要比较两个编码器，可为第二个编码器指定不同的前缀，例如 `analysis.add_embeddings(other_encoder, prefix="Conv")`。重新过滤事件后，需要再次提取波形特征。

## 选择预训练模型

PoreMind 提供 [10 种自编码器架构](../models.md#self-supervised-waveform-embeddings)和 66 组预训练权重。每种架构都有 8、16 和 32 维可选。[模型目录](https://github.com/LuChenLab/PoreMind/tree/main/pretrained_models)列出了预训练数据来源及默认配置的选择依据。

即使输出维度相同，网络结构也可能不同。可通过完整的模型标识符指定权重。例如，以下模型包含五个残差块，同样为每个事件提取 32 个特征。

```python
catalog = PoreMindWaveformEncoder.list_pretrained()
five_block = PoreMindWaveformEncoder.from_pretrained("ResidualConv1DAE/latent32_b5")
```

### 波形预处理

全部 66 组预训练权重采用相同的输入格式。PoreMind 从去噪后的电流轨迹中截取事件波形，并在轨迹范围允许时，向事件起点前和终点后各延伸一个采样点。随后按 `(I₀ − I) / I₀` 归一化电流，再通过线性插值将波形重采样至 100 点。其中，`I₀` 为基线电流，`I` 为各采样点的电流。

重采样后，所有波形长度相同。如果事件的实际驻留时间对分类有意义，可将 `duration_s` 与嵌入向量一起输入分类器。

### 模型存储与计算设备

PoreMind 依次在本地仓库和缓存目录 `~/.cache/poremind/models/v1/` 中查找配置与权重。缺少的文件会从 GitHub 下载并缓存。离线使用时，可通过 `PoreMindWaveformEncoder.load(directory)` 加载包含 `config.json` 和 `best_model.pt` 的本地目录。

编码器默认优先使用 CUDA，若不可用则使用 CPU。加载模型时也可指定 `device="cpu"` 或 `device="cuda"`。

## 使用自己的数据训练编码器

若要评估模型在独立样本上的表现，请先留出测试样本。以下示例中的 `analysis` 只包含用于模型开发的样本。按 `sample_id` 分组后，同一样本的所有事件只会进入训练集或验证集中的一组。这种划分方式至少需要两个不同的样本。

```python
groups = analysis.filtered_df["sample_id"]
encoder = PoreMindWaveformEncoder("Conv1DAE", latent_dim=16)
encoder.fit(analysis, epochs=100, groups=groups)
encoder.save("runs/my_encoder")
```

`fit` 从随机初始化的权重开始训练。默认抽取 20% 的组作为验证集。省略 `groups` 时，程序会随机抽取 20% 的事件用于验证。联合训练多个规模差异较大的数据集时，可通过 `dataset_ids` 指定每个事件的数据来源，并设置 `balanced_sampling=True`，使各数据集在训练中被抽到的概率相同。

## 微调已有模型

`finetune` 从当前权重继续训练。下例加载自行保存的编码器。若要微调官方预训练模型，可用 `PoreMindWaveformEncoder.from_pretrained()` 初始化 `adapted`。若要继续按样本划分，请在微调时再次传入 `groups`。

```python
adapted = PoreMindWaveformEncoder.load("runs/my_encoder")
adapted.finetune(analysis, epochs=20, lr=1e-4, groups=groups)
adapted.save("runs/adapted")
cols = analysis.add_embeddings(adapted)
```

### 评估重构质量

训练和微调均保留验证集重构均方误差（MSE）最低时的权重。通过 `adapted.history` 可比较训练误差和验证误差随训练轮次的变化。以下两个方法分别返回重构波形和逐事件重构误差，排列顺序与 `analysis.filtered_df` 一致。

```python
reconstructed = adapted.reconstruct(analysis)
errors = adapted.reconstruction_error(analysis)
```

重构误差越小，说明重构波形越接近输入波形。要判断这些特征能否区分不同类别的事件，还需要单独评估分类效果。

## 对新样本中的事件进行分类

下例将嵌入向量与五个手工设计特征合并，用于训练分类器。训练事件需要有类别标签，每类事件数应满足五折交叉验证的要求。`new_sample_paths` 是以新样本 ID 为键、文件路径为值的字典。

```python
hand = ["duration_s", "blockade_ratio", "segment_std", "segment_skew", "segment_kurt"]
package = analysis.build_best_model(feature_cols=hand + cols, cv=5)
other, predictions = analysis.classify_new_samples(new_sample_paths)
```

如果只使用自监督特征，传入 `feature_cols=cols` 即可。PoreMind 会保存训练分类器时使用的编码器副本，并用它处理新样本。若希望分类器使用微调后的权重，请重新提取特征并训练分类器。

**如何评估跨样本泛化能力？** `groups` 只控制自编码器训练时的数据划分。`build_best_model` 按事件进行交叉验证，同一样本的事件可能分布在不同折中，编码器也可能已经接触过验证折中的事件。评估跨样本泛化能力时，应使用未参与预训练、微调或分类器训练的独立样本。

[本地界面指南](../local-ui.md)介绍了对应的 Gradio 操作。[示例 Notebook](https://github.com/LuChenLab/PoreMind/blob/main/notebooks/self_supervised_learning.ipynb) 使用模拟数据演示完整流程。
