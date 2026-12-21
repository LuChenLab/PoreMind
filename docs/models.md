# Supported models

PoreMind can classify events from a table of features or directly from current waveforms. If class labels are unavailable, a self-supervised encoder can still learn waveform features for exploratory analysis.

## Classical machine learning

`build_best_model` evaluates the built-in scikit-learn model set using event features and cross-validation. By default, it uses `duration_s`, `blockade_ratio`, `segment_std`, `segment_skew`, and `segment_kurt`.

```python
best_pkg = analysis.build_best_model(cv=5, scoring="accuracy")
```

## Waveform classifiers

`build_DL_model` supports `1D-CNN`, `residual-CNN`, `MAGJAM`, and `MAGJAM_d4`. MAGJAM reads the event waveform directly and disables handcrafted feature concatenation.

```python
# MAGJAM d8 (default)
magjam_d8 = analysis.build_DL_model(
    model_name="MAGJAM",
    interp_length=500,
    interp_method="interp",
    device="cuda",
    cv=5,
)

# MAGJAM d4
magjam_d4 = analysis.build_DL_model(
    model_name="MAGJAM_d4",
    interp_length=500,
    interp_method="interp",
    device="cuda",
    cv=5,
)
```

`interp_length` defaults to 500. `interp_method="interp"` linearly resamples each event waveform; `interp_method="padding"` pads short waveforms with zeros and center-crops long waveforms. For MAGJAM, the d8 variant is the default and d4 is shallower.

<p align="center"><img src="../_generated/dlmagjam.png" alt="Overview of the MAGJAM framework" width="85%"></p>
<p align="center">Overview of the MAGJAM framework</p>

For a custom DL extractor, pass an instantiated `torch.nn.Module` as `model`; a string naming a class is not a module instance. See the [DL model API reference](functions/build_DL_model.md).

## Save, reload, and predict

The model-package helpers serialize and load supported model dictionaries. See [`save_model_package`](functions/save_model_package.md) and [`load_model_package`](functions/load_model_package.md). For predictions on new traces, use [`classify_new_samples`](functions/classify_new_samples.md).

## Self-supervised waveform embeddings

Each autoencoder learns to reconstruct the waveform of a filtered event. The encoder produces one vector per event. The pretrained models accept 100-point waveforms and produce 8, 16 or 32 features. Several configurations are available for some combinations of architecture and dimension.

| Architecture | Waveform representation | Checkpoints |
| --- | --- | ---: |
| `LinearAE` | Linear projection | 3 |
| `MLPAE` | Multilayer perceptron | 6 |
| `Conv1DAE` | One-dimensional convolutions | 3 |
| `ResidualConv1DAE` | Convolutions with residual connections | 6 |
| `DilatedConv1DAE` | Dilated convolutions | 6 |
| `DilatedResidualConv1DAE` | Dilated convolutions with residual connections | 6 |
| `LSTMAE` | Long short-term memory (LSTM) network | 12 |
| `BiLSTMAE` | Bidirectional LSTM network | 12 |
| `TransformerAE` | Transformer encoder | 6 |
| `CNNTransformerAE` | Convolutional layers followed by a Transformer encoder | 6 |

The [self-supervised learning guide](self-supervised.md) covers model selection, training and fine-tuning. To use the resulting features for PCA or classical classification, pass the column names returned by `analysis.add_embeddings(encoder)` to `feature_cols`.
