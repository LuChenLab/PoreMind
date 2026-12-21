# Waveform embeddings

Use this optional extension after S8 event filtering and QC approval. Use only when requested or approved by the user. Preserve the accepted event boundaries. Skip this step by default.

```python
from poremind import PoreMindWaveformEncoder

encoder = PoreMindWaveformEncoder.from_pretrained("ResidualConv1DAE", latent_dim=32)
cols = analysis.add_embeddings(encoder)
```

For a user checkpoint call `PoreMindWaveformEncoder.load(path)`. For new weights instantiate the requested architecture and call `encoder.fit(analysis)`. Use `encoder.finetune(analysis)` only on explicit request. Save new weights outside the official directory. Preserve sample separation for evaluation. Never infer independent validation from event-level CV.

Save the returned AE_1 through AE_N columns with event identifiers in s7_filter/embeddings.csv. Record encoder.config, source ID or path, training groups, and seed in the run log. Keep visualization for S9. Recompute after re-filtering. Stop for confirmation before moving on.

## Required Comparison

When embeddings are later used in modeling, compare:

1. Handcrafted features only.
2. Encoder embeddings only.
3. Handcrafted + embeddings.

Do not report embeddings alone as the final modeling result unless the user explicitly asks for that.

## Good Use Cases

Use embeddings when amino acid, peptide, or nucleic-acid events have complex waveform shapes; handcrafted features overlap strongly; events are multi-level; or the user wants unsupervised waveform visualization. Do not run embeddings by default.

Avoid embeddings when event boundaries are unreliable, class counts are very small, sample groups are not confirmed, or the user only wants quick event counting.
