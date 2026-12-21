# Pretrained waveform autoencoders

PoreMind provides 66 pretrained models for extracting features from single-molecule nanopore events. Each model learns to reconstruct the current waveform of an individual event. The encoder produces an embedding with 8, 16 or 32 dimensions.

## Pretraining data

The pooled dataset contained 80,250 events before partitioning into training, validation and test sets.

| Dataset | Events |
| --- | ---: |
| Amino acids recorded with MspA nanopores | 70,358 |
| RNA length and conformation measurements with glass nanopores | 8,862 |
| DNA oligonucleotides, poly(dA) and poly(dC) | 1,030 |

The original split was stratified by class within each dataset at the event level. For studies of generalization to new samples, evaluate the model on independent recordings.

## Architectures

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

## Model selection

`PoreMindWaveformEncoder.from_pretrained()` loads the 32-dimensional `ResidualConv1DAE` with three residual blocks. For other architecture and dimension combinations, the default checkpoint has the lowest validation reconstruction mean squared error among matching runs. Reconstruction error measures waveform fidelity. Classification accuracy depends on the downstream task.

[registry.json](registry.json) lists each model identifier, original run name, validation error, default selection and SHA-256 checksums. Each model directory contains the architecture and training parameters in `config.json` and the PyTorch weights in `best_model.pt`.

## Extract features

For each filtered event, PoreMind includes one additional sampling point on either side where available, normalizes the current relative to the baseline and linearly resamples the waveform to 100 points.

```python
from poremind import PoreMindWaveformEncoder

encoder = PoreMindWaveformEncoder.from_pretrained("ResidualConv1DAE/latent32_b3")
cols = analysis.add_embeddings(encoder)
```

See the [waveform feature guide](../docs/self-supervised.md) for training, fine-tuning and classification.

## Data availability and citation

The original weights, model configurations and evaluation outputs are archived in *PoreMind code and in-house data*, [Figshare, version 1](https://doi.org/10.6084/m9.figshare.34328895.v1). To document an analysis, report the archive DOI, the full model identifier and any fine-tuning performed on your samples.
