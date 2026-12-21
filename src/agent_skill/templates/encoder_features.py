"""Optional post-filtering waveform features."""
from pathlib import Path

import pandas as pd


def encode_events_with_poremind_encoder(analysis, encoder=None, prefix="AE"):
    """Attach a snapshot to the analysis and return the embedding columns."""
    from poremind import PoreMindWaveformEncoder

    if encoder is None:
        encoder = PoreMindWaveformEncoder.from_pretrained("ResidualConv1DAE")
    cols = analysis.add_embeddings(encoder, prefix=prefix)
    return analysis.filtered_df[cols].copy()


def save_embeddings(emb_df: pd.DataFrame, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    emb_df.to_csv(path, index=False)
    return str(path)
