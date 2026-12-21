# PoreMind waveform checkpoints

The 66 configuration and weight pairs come from the [original archive](https://doi.org/10.6084/m9.figshare.34328895.v1). Each directory contains the original config.json and best_model.pt. The training sets cover MspA amino acids, glass nanopore RNA and DNA oligos. The registry records original run names, SHA-256 digests and default selections. For each architecture and latent size, shorthand selects the lowest validation reconstruction MSE, except ResidualConv1DAE at 32 dimensions which preserves the three-block comparison run. These selections do not rank classifiers.

Architectures include LinearAE, MLPAE, Conv1DAE, ResidualConv1DAE, DilatedConv1DAE, DilatedResidualConv1DAE, LSTMAE, BiLSTMAE, TransformerAE and CNNTransformerAE. Each supports 8, 16 and 32 dimensions in the catalog.

See the [tutorial](../docs/self-supervised.md) for loading, adaptation and prediction. Keep these files outside the Python distribution. Save custom models under runs/ or another user directory.
