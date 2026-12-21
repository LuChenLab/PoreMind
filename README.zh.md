# PoreMind<img src="src/ui/assets/poremind_logo.png" align="right" height="100" />

[English](./README.md) | [中文](./README.zh.md)

PoreMind 是用于单分子纳米孔电流分析的 Python 框架。它可以从多个样本的 ABF 或 CSV 记录中检测单分子事件，提取波形和事件特征，并利用训练好的模型对新样本中的事件进行分类。

**核心功能**

- **事件记录**　每个事件都保留样本来源、起止时间和局部基线，可据此回到原始电流轨迹，核对波形与提取的特征。
- **信号处理与质量控制**　根据噪声水平、基线漂移和事件方向选择降噪与检测方法。按阻断比筛选事件、识别异常值后，可通过 PCA、t-SNE 或 UMAP 查看事件分布。
- **事件分类**　既可以用驻留时间、阻断比等特征训练 10 种传统机器学习模型，也可以将波形直接输入 `1D-CNN`、`residual-CNN`、`MAGJAM` 或自定义 PyTorch 模型。
- **自监督学习**　自编码器无需类别标签即可从电流波形中提取特征。这些特征可以单独用于降维和分类，也可以与手工设计的特征结合使用。
- **使用方式**　可通过 Python API 编写分析脚本，在本地 Web 界面中逐步操作，或借助 PoreMind Agent Skill 用自然语言描述分析需求。

## 安装

项目要求 Python 3.10 或更高版本。通过 PyPI 安装：

```bash
pip install poremind
```

按需安装可选功能依赖：

```bash
pip install "poremind[abf]"       # 读取 ABF 文件
pip install "poremind[dl]"        # 深度学习训练与预测
pip install "poremind[explain]"   # DL 波形归因分析
pip install "poremind[umap]"      # UMAP 降维
pip install "poremind[xgboost]"   # XGBoost 支持
pip install "poremind[all]"      # 安装全部可选功能
```

如需使用 GitHub 上最新的自监督学习功能，请从源码安装。安装命令中的 `[all]` 包含全部可选依赖。

1. 打开 PoreMind 的 GitHub 仓库，点击 **Code → Download ZIP** 下载压缩包。
2. 解压 ZIP 文件，进入解压后的项目文件夹。
3. 在项目根目录打开终端。该目录应能看到 `pyproject.toml` 和 `src/`。

```bash
conda create -n poremind python=3.10 -y
conda activate poremind
pip install -e ".[all]"
```

## 文档

- 项目文档：[PoreMind 在线文档](https://LuChenLab.github.io/PoreMind/)

## 快速开始（API）

在 `sample_paths` 中填写样本 ID 及对应的文件路径。提取特征时，PoreMind 根据 `sample_to_group` 将样本所属的实验组写入每个事件的 `label` 列。

```python
from poremind import create_analysis_object

analysis = create_analysis_object(
    {"std_A_01": "std_A_01.abf", "std_B_01": "std_B_01.abf"},
    sample_to_group={"std_A_01": "A", "std_B_01": "B"},
    reader="abf",
).load()

analysis.denoise()  # Python API 默认：butterworth_filtfilt

# 在局部时间窗口内快速调试事件检测参数。
preview_events = analysis.detect_events_simple(
    detect_method="threshold",
    start_ms=0.0,
    end_ms=1000.0,
)

# 对已加载轨迹完整检测事件，然后提取和过滤特征。
analysis.detect_events(detect_method="threshold")
features = analysis.extract_features()
analysis.filter_events(
    method="blockade_gmm",
    parameters={"n_components": 2, "prior_mean": None},
    blockage_lim=(0.1, 1.0),
)

# 查看事件特征并训练传统 ML 模型。
analysis.do_pca(feature_cols=["duration_s", "blockade_ratio"], data="filtered")
best_pkg = analysis.build_best_model(cv=5, scoring="accuracy")
analysis.pl.model_cm(model_name=best_pkg["best_model"], split="test")

# 可选的 DL 训练；环境未安装 PyTorch 时需先安装。
dl_pkg = analysis.build_DL_model(
    model_name="MAGJAM",       # d8；d4 版本使用 "MAGJAM_d4"
    interp_length=500,
    interp_method="interp",   # 或 "padding"
    device="cuda",            # CUDA 不可用时自动回退到 CPU
    cv=5,
)

# 使用已训练的 MAGJAM 模型包预测新轨迹中的事件。
new_analysis, predictions = analysis.classify_new_samples(
    {"unknown_01": "unknown_01.abf"},
    reader="abf",
    model="MAGJAM",
)
```

### 深度学习模型

**MAGJAM** 是一种多阶段时序模型，通过分析事件期间离子电流随时间的变化来区分不同类型的事件。在本项目比较的 14 种方法中，MAGJAM 在 SG15、GIN24、CA20 和 DNA8 四个数据集上的平均测试准确率最高。各数据集在计算平均值时权重相同。

<p align="center"><img src="./dlmagjam.png" alt="Overview of the MAGJAM framework" width="85%"></p>
<p align="center">Overview of the MAGJAM framework</p>

MAGJAM 有两种网络深度。`model_name="MAGJAM"` 对应默认的 d8 版本，`model_name="MAGJAM_d4"` 对应较浅的 d4 版本。

```python
# MAGJAM d8（默认）
magjam_d8_pkg = analysis.build_DL_model(
    model_name="MAGJAM",
    device="cuda",
    interp_length=500,
    cv=5,
)

# MAGJAM d4
magjam_d4_pkg = analysis.build_DL_model(
    model_name="MAGJAM_d4",
    device="cuda",
    interp_length=500,
    cv=5,
)
```

以下示例使用内置的残差卷积神经网络。

```python
residual_pkg = analysis.build_DL_model(
    model=None,
    model_name="residual-CNN",
    device="cuda",
    interp_length=500,
    expand=50,
    scale="mad",
    epoch=30,
    batch_size=64,
    learning_rate=1e-4,
    early_stop_patience=5,
    cv=5,
)
```

也可以自定义一维卷积神经网络。

```python
import torch
import torch.nn as nn


class one_DCNN(nn.Module):
    def __init__(self, out_dim: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, out_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


cnn_pkg = analysis.build_DL_model(
    model=one_DCNN(),
    model_name="1D-CNN",
    device="cuda",
    interp_length=500,
    expand=50,
    scale="mad",
    epoch=30,
    batch_size=64,
    learning_rate=1e-4,
    early_stop_patience=5,
    cv=5,
)
```

### 模型可解释性分析

对于传统机器学习模型，PoreMind 通过置换特征重要性评估各项特征对预测的影响。计算时，程序依次打乱每一列特征，观察模型评分下降的幅度。评分降幅越大，说明模型在这组数据上越依赖该特征。这一结果不能用于推断因果关系。请先用 `build_best_model` 训练分类器。

```python
ml_explanation = analysis.explain_ml(
    model_name=best_pkg["best_model"],  # 可省略，默认解释当前选出的最佳模型
    data="filtered",
    scoring="accuracy",
    n_repeats=10,
)
print(ml_explanation["ranking"])
ml_explanation["ax"].figure  # 在 Notebook 中显示置换特征重要性图
```

对于以事件波形为输入的深度学习模型，积分梯度（Integrated Gradients）以参考波形为基准，估计各采样点对模型输出的贡献。运行前需安装 `captum` 和 `tqdm`，并将 `model_name` 设为训练时使用的模型名称。下例展示如何查看样本 `A8` 的波形归因结果。

```python
analysis.explain_dl(
    model_name="residual-CNN",
    method="integrated_gradients",
    baseline="zero",
    n_steps=50,
)
analysis.pl.attribute(
    sample_id="A8",
    event_index=1,
    model_name="residual-CNN",
)
```

## 自监督学习

PoreMind 提供 10 种自编码器架构和 66 组预训练权重，用于从纳米孔事件波形中提取特征。完成事件过滤后，**任选以下一种方式**获取编码器。训练和微调自编码器均无需类别标签。

**1. 加载本研究的预训练模型**

```python
from poremind import PoreMindWaveformEncoder

encoder = PoreMindWaveformEncoder.from_pretrained("ResidualConv1DAE", latent_dim=32)
```

**2. 使用自己的数据从头训练**

```python
from poremind import PoreMindWaveformEncoder

encoder = PoreMindWaveformEncoder("ResidualConv1DAE", latent_dim=32)
encoder.fit(analysis, epochs=100, batch_size=512)
encoder.save("./my_encoder")
```

**3. 微调本研究的预训练模型或自己保存的模型**

```python
from poremind import PoreMindWaveformEncoder

encoder = PoreMindWaveformEncoder.from_pretrained("ResidualConv1DAE", latent_dim=32)
# 如需微调本地模型，用下一行替换上面的加载语句。
# encoder = PoreMindWaveformEncoder.load("./my_encoder")
encoder.finetune(analysis, epochs=20, lr=1e-4)
encoder.save("./finetuned_encoder")
```

### 提取特征与事件分类

以上三种方式都可以使用下面的代码。`add_embeddings` 将波形特征写入 `analysis.filtered_df`，并返回新增的列名。主成分分析无需标签。仅当各类别的标注事件数足以进行五折交叉验证时，才运行最后一行。

```python
cols = analysis.add_embeddings(encoder)
analysis.do_pca(feature_cols=cols)
analysis.build_best_model(feature_cols=cols, cv=5)
```

### 支持的自编码器

用下表中的 `model_name` 指定架构。所有模型均支持 `input_len`、`latent_dim` 和 `dropout`。预训练模型的输入为重采样至 100 点的波形，每个事件可提取 8、16 或 32 个特征。

| 模型 | `model_name` | 模型结构 | 主要参数 |
| --- | --- | --- | --- |
| Linear AE | `LinearAE` | 线性编码器与线性解码器 | `latent_dim` |
| MLP AE | `MLPAE` | 多层全连接网络，使用非线性激活函数 | `hidden_dims` |
| 1D CNN AE | `Conv1DAE` | 通过多层一维卷积提取局部波形特征 | `channels`, `kernel_size` |
| Residual CNN AE | `ResidualConv1DAE` | 通过残差连接传递卷积层的输入信息 | `channels`, `num_blocks`, `kernel_size` |
| Dilated CNN AE | `DilatedConv1DAE` | 通过不同膨胀率的空洞卷积提取多时间尺度特征 | `channels`, `dilations`, `kernel_size` |
| Dilated residual CNN AE | `DilatedResidualConv1DAE` | 在空洞卷积块中引入残差连接 | `channels`, `dilations`, `kernel_size` |
| LSTM AE | `LSTMAE` | 使用 LSTM 编码和重构电流序列 | `hidden_size`, `num_layers` |
| BiLSTM AE | `BiLSTMAE` | 双向 LSTM 编码器与单向 LSTM 解码器 | `hidden_size`, `num_layers` |
| Transformer AE | `TransformerAE` | 结合位置编码和多头自注意力机制建模时间依赖关系 | `d_model`, `nhead`, `num_layers`, `dim_feedforward` |
| CNN–Transformer AE | `CNNTransformerAE` | 先用一维卷积提取局部特征，再用 Transformer 编码器建模特征间的关系 | `cnn_channels`, `kernel_size`, `d_model`, `nhead`, `num_layers`, `dim_feedforward` |

[预训练模型](pretrained_models/README.md) · [预训练与微调教程](docs/zh/self-supervised.md) · [Notebook 示例](notebooks/self_supervised_learning.ipynb)

## Notebook 示例

[分步分析示例](./notebooks/step_by_step_analysis.ipynb) 演示了从读取电流记录到预测新样本的完整流程。

## 本地 Web UI

在项目环境中启动 Gradio 应用：

```bash
poremind-ui
# 或在源码目录中运行
python -m ui.app
```

启动后，在浏览器中打开终端显示的本地地址。默认地址为 <http://127.0.0.1:7860/>。

UI 按九个步骤组织：**Import**（导入）、**Preprocess**（预处理）、**Pre-Events**（局部检测调参）、**Events**（完整事件检测）、**Features & Filter**（特征与过滤）、**Reduction**（降维）、**Train Model**（模型训练）、**Predict**（预测）和 **Export**（导出）。

若要提取自监督特征，在第 5 步完成过滤后展开 **Self-supervised learning**。第 8 步可加载已保存的分类器，对新样本中的事件进行预测。

[YouTube](https://youtu.be/kSs1sbFrdPc) 上有 PoreMind 本地 Web UI 的演示视频：

![PoreMind Local Web UI demonstration](./poremind_ui_demo.png)

## 使用说明

- **输入数据**　ABF 读取器默认加载所有通道（channel）和扫描段（sweep）。CSV 文件必须包含 `current` 列。如果没有 `time` 列，请在读取时指定采样率。
- **标签与分组**　未指定 `sample_to_group` 时，请在监督训练前补充 `label` 列。训练自编码器无需类别标签。
- **预处理**　降噪方法包括 `butterworth_filtfilt`、`moving_average`、`median`、`drift_corrected_moving_average` 和 `none`。
- **事件检测**　支持 `threshold`、`zscore_threshold`、`cusum`、`pelt` 和 `hmm`。Python API 默认使用 `detect_direction="down"`、`baseline_method="rolling_quantile"`（`window=10000`、`q=0.5`）和 `exclude_current=True`。默认不合并相邻事件，也支持 `global_quantile` 和 `global_median` 基线。复现分析时请显式设置参数，因为界面与 Python API 的默认值可能不同。
- **特征与过滤**　默认事件特征包括 `duration_s`、`blockade_ratio`、`segment_std`、`segment_skew` 和 `segment_kurt`。过滤方法包括 `blockade_gmm`、`peak_detection`、`isolation_forest`、`lof` 和 `knn_background`。程序先按 `blockage_lim=(0.1, 1.0)` 去除阻断比超出范围的事件。
- **模型选择**　`build_best_model` 比较基于特征的分类器。`build_DL_model` 支持 `1D-CNN`、`residual-CNN`、`MAGJAM` 和 `MAGJAM_d4`。两种 MAGJAM 模型都直接使用事件波形。
- **波形长度**　`build_DL_model` 默认通过线性插值将波形重采样至 500 点。设置 `interp_method="padding"` 后，较短的波形会在末尾补零，较长的波形则从中间截取指定长度。预训练自编码器使用 100 点波形。
- **新样本预测**　`classify_new_samples` 可使用传统 ML 或 DL 模型预测事件类别。ML 结果列为 `pred_label` 和 `pred_proba_<class>`。DL 结果列为 `pred_label_<model_name>` 和 `pred_proba_<class>_<model_name>`。
- **模型解释**　安装 PyTorch、Captum 和 tqdm 后，可通过 `analysis.explain_dl` 和 `analysis.pl.attribute` 查看波形各部分对预测的贡献。`analysis.plot` 是 `analysis.pl` 的别名。

## 许可

PoreMind 根据 [PolyForm Noncommercial License 1.0.0](./LICENSE) 授权使用。该许可允许非商业用途，不限于科研。商业用途需另行取得版权持有者授权。具体条款见许可文件。

## 联系与引用

如需报告问题或提出功能建议，请前往 [GitHub Issues](https://github.com/LuChenLab/PoreMind/issues)。

Defu Liu#, Jing-wen Lin⁎, Lu Chen⁎, et al. (2023). *PoreMind: a unified computational framework for single-molecule nanopore signal analysis.* [GitHub 仓库](https://github.com/LuChenLab/PoreMind)。
