# Self-supervised waveform features

Install the DL extra from the checkout with `pip install -e ".[dl]"`. Start with an analysis that has completed event detection, feature extraction and filtering. Check the event boundaries and the baseline before training. The encoder reads denoised signals for the rows of `analysis.filtered_df`.

## Use a published model

```python
from poremind import PoreMindWaveformEncoder

encoder = PoreMindWaveformEncoder.from_pretrained("ResidualConv1DAE", latent_dim=32)
cols = analysis.add_embeddings(encoder)
analysis.do_pca(feature_cols=cols)
```

Each retained event receives one row of features. The returned list contains `AE_1` through `AE_32`. Reusing a prefix replaces its columns. Pass `prefix="second"` to keep a separate set. After re-filtering, extract embeddings again.

The default uses the three-block residual model from the comparison notebooks. All 66 checkpoints use 100 interpolated points, one extra sample on each side and blockade scaling. Call `PoreMindWaveformEncoder.list_pretrained()` to inspect the catalog. Pass a full key such as `"ResidualConv1DAE/latent32_b5"` to select a specific run. A checkout uses local weights. Installed packages fetch the catalog and the chosen pair of files into `~/.cache/poremind/models/v1` on first use. Use `load(directory)` for offline work. Set `device="cpu"` to force CPU execution.

## Train and fine-tune

```python
encoder = PoreMindWaveformEncoder("Conv1DAE", latent_dim=16)
encoder.fit(analysis, epochs=100, groups=analysis.filtered_df["sample_id"])
encoder.save("runs/my_encoder")

adapted = PoreMindWaveformEncoder.load("runs/my_encoder")
adapted.finetune(analysis, epochs=20, lr=1e-4)
adapted.save("runs/adapted")
cols = analysis.add_embeddings(adapted)
```

For official weights, call `finetune` directly on the result of `from_pretrained`. Training starts from random weights with `fit`. Fine-tuning starts from current weights and minimizes waveform reconstruction MSE. Neither step requires labels. The best validation epoch is retained. Inspect `encoder.history`, `encoder.reconstruct(analysis)` and `encoder.reconstruction_error(analysis)` for quality checks.

Provide at least two independent groups when using `groups`. Omitting it gives a random event split. Pass `dataset_ids` and `balanced_sampling=True` to balance training sources. Keep independent test samples out of both training and adaptation. This split only controls reconstruction training. Downstream event-level cross-validation can overestimate generalization, especially if representation learning saw the validation events.

## Classify new samples

```python
hand = ["duration_s", "blockade_ratio", "segment_std", "segment_skew", "segment_kurt"]
package = analysis.build_best_model(feature_cols=hand + cols, cv=5)
other, predictions = analysis.classify_new_samples(new_sample_paths)
```

Use labeled events with enough examples per class for the selected folds. Pass only `cols` for embedding-only classification. The classifier stores a CPU snapshot of the encoder for new samples. Refit the classifier if you want to use newly adapted weights.

In the local UI, open **Self-supervised learning** after filtering. Choose Official, Local or Train. Set a new output folder name to save weights under `ui_exports/encoders`. Extract embeddings, then apply Handcrafted, Embedding or Combined to the reduction and classical ML selectors.
