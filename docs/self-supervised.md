# Self-supervised learning for event waveforms

An autoencoder learns to reconstruct a current waveform from a small set of numbers called an *embedding*. No class labels are required. In PoreMind, each embedding describes one event. You can use it to compare waveform shapes or combine it with measurements such as dwell time and blockade ratio.

## Extract embeddings

Install the deep learning dependencies from the PoreMind source directory with `pip install -e ".[dl]"`. The example assumes that you have [detected and filtered events](workflow.md) and checked their boundaries and baselines.

```python
from poremind import PoreMindWaveformEncoder

encoder = PoreMindWaveformEncoder.from_pretrained("ResidualConv1DAE", latent_dim=32)
cols = analysis.add_embeddings(encoder)
analysis.do_pca(feature_cols=cols)
```

The default `ResidualConv1DAE` has three residual blocks. It maps each waveform to 32 values. `add_embeddings` adds these values to the corresponding row of `analysis.filtered_df` and returns the column names `AE_1` through `AE_32`. The PCA above uses only these columns.

Reusing a prefix replaces the previous embeddings. To compare two encoders, give the second one a distinct prefix, for example `analysis.add_embeddings(other_encoder, prefix="Conv")`. Extract the embeddings again if you rerun event filtering.

## Choose a pretrained model

PoreMind provides 66 sets of pretrained weights across [10 architectures](models.md#self-supervised-waveform-embeddings). Each architecture is available with 8, 16 or 32 embedding dimensions. The [model catalog](https://github.com/LuChenLab/PoreMind/tree/main/pretrained_models) describes the training data and the default configuration for each architecture and dimension.

Some configurations share the same embedding dimension. The full identifier selects a specific set of weights. For example, the five-block residual model also produces 32 features per event.

```python
catalog = PoreMindWaveformEncoder.list_pretrained()
five_block = PoreMindWaveformEncoder.from_pretrained("ResidualConv1DAE/latent32_b5")
```

### Waveform preprocessing

All 66 models use the same input format. PoreMind takes the denoised current trace and includes one additional sampling point before and after each event where available. It normalizes the current relative to the baseline using `(I₀ − I) / I₀`, where `I₀` is the baseline current, then linearly interpolates the waveform to 100 points.

Resampling gives every waveform the same length. To retain absolute dwell time as a separate predictor, include `duration_s` alongside the embedding columns.

### Storage and device selection

PoreMind looks for the model configuration and weights in the local repository, then in `~/.cache/poremind/models/v1/`. Missing files are downloaded from GitHub and cached for reuse. For offline analysis, `PoreMindWaveformEncoder.load(directory)` reads a directory containing `config.json` and `best_model.pt`.

The encoder uses CUDA when available and otherwise runs on the CPU. Both loading methods accept `device="cpu"` or `device="cuda"`.

## Train an encoder on your own events

Reserve independent test samples before training or fine-tuning. In the following example, `analysis` contains only the samples available for model development. Passing sample IDs keeps all events from each sample together in either the training or validation set. This requires at least two distinct samples.

```python
groups = analysis.filtered_df["sample_id"]
encoder = PoreMindWaveformEncoder("Conv1DAE", latent_dim=16)
encoder.fit(analysis, epochs=100, groups=groups)
encoder.save("runs/my_encoder")
```

`fit` initializes new weights. By default, the validation split is 20% of the groups, or 20% of the events if you omit `groups`. When pooling datasets of different sizes, pass one source identifier per event in `dataset_ids` and set `balanced_sampling=True` to give each source equal expected weight during training.

## Fine-tune an existing encoder

`finetune` continues training from the current weights. The example loads a saved encoder. To adapt a published model instead, initialize `adapted` with `PoreMindWaveformEncoder.from_pretrained()`. Supply the grouping variable on each training call.

```python
adapted = PoreMindWaveformEncoder.load("runs/my_encoder")
adapted.finetune(analysis, epochs=20, lr=1e-4, groups=groups)
adapted.save("runs/adapted")
cols = analysis.add_embeddings(adapted)
```

### Assess reconstruction quality

Both methods retain the weights with the lowest validation mean squared error (MSE). The `adapted.history` table reports training and validation errors for each epoch. To inspect individual events, use the reconstructed waveforms and their errors in the same row order as `analysis.filtered_df`.

```python
reconstructed = adapted.reconstruct(analysis)
errors = adapted.reconstruction_error(analysis)
```

A low reconstruction error indicates that the model preserves the input waveform. Whether the embedding distinguishes event classes requires a separate classification analysis.

## Classify events in new samples

For labeled data, the following example combines the embeddings with five handcrafted features. Each class needs enough events for five folds. Define `new_sample_paths` as a mapping from sample IDs to recording paths.

```python
hand = ["duration_s", "blockade_ratio", "segment_std", "segment_skew", "segment_kurt"]
package = analysis.build_best_model(feature_cols=hand + cols, cv=5)
other, predictions = analysis.classify_new_samples(new_sample_paths)
```

Use `feature_cols=cols` to evaluate embeddings alone. PoreMind retains a copy of the encoder used for classification and applies it to new events. After further fine-tuning, regenerate the embeddings and refit the classifier to use the updated weights.

**Validation across samples.** The `groups` argument controls the reconstruction split only. `build_best_model` uses event-level cross-validation. Events from one sample may occur in several folds, and the encoder may already have seen validation events. To assess performance on independent samples, evaluate the complete workflow on samples excluded from both representation learning and classifier training.

See the [local Web UI guide](local-ui.md) for the same workflow in Gradio and the [example notebook](https://github.com/LuChenLab/PoreMind/blob/main/notebooks/self_supervised_learning.ipynb) for a complete analysis with simulated data.
