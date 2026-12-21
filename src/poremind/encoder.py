"""Self-supervised representations of filtered PoreMind events."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .autoencoders import MODEL_REGISTRY, build_model

_LOCAL = Path(__file__).resolve().parents[2] / "pretrained_models"
_CACHE = Path.home() / ".cache" / "poremind" / "models" / "v1"
_URL = "https://raw.githubusercontent.com/LuChenLab/PoreMind/main/pretrained_models/"


def _asset(name, digest=None):
    """Prefer a checkout, then a verified cache. Never overwrite checkout files."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*\.[a-z]+", name):
        raise ValueError("Invalid asset path")
    target = _CACHE / name
    for path in (_LOCAL / name, target):
        if path.is_file() and (not digest or hashlib.sha256(path.read_bytes()).hexdigest() == digest):
            return path
    with urlopen(_URL + name, timeout=60) as response:
        data = response.read()
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}")
    if not digest:
        json.loads(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(target)
    return target


class PoreMindWaveformEncoder:
    """Learn a fixed-length representation of each filtered nanopore event.

    Parameters
    ----------
    model_name : str
        Autoencoder architecture. The default is ResidualConv1DAE.
    latent_dim : int
        Number of features per event (default 32).
    input_len : int
        Number of points after linear interpolation (default 100).
    expand : int
        Additional samples on each side of the event, clipped at the trace
        boundaries (default 1).
    scale : str or None
        Waveform normalization. Options are "blockade" (default), "mad",
        "minmax" and "none".
    device : str
        "auto" uses CUDA when available and CPU otherwise.
    **kwargs
        Architecture parameters such as num_blocks for ResidualConv1DAE.
    """

    def __init__(self, model_name="ResidualConv1DAE", latent_dim=32, *, input_len=100,
                 expand=1, scale="blockade", device="auto", **kwargs):
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Choose one of {list(MODEL_REGISTRY)}")
        if input_len < 1 or latent_dim < 1 or expand < 0:
            raise ValueError("Invalid waveform or embedding dimensions")
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                                   if device == "auto" else device)
        self.config = dict(model_name=model_name, latent_dim=latent_dim, input_len=input_len,
                           expand=expand, scale=scale, **kwargs)
        self.model = None
        self.history = pd.DataFrame()

    @staticmethod
    def list_pretrained():
        """Return a dictionary of checkpoint IDs, default selections and file checksums."""
        return json.loads(_asset("registry.json").read_text(encoding="utf8"))

    @classmethod
    def from_pretrained(cls, model_name="ResidualConv1DAE", latent_dim=None, device="auto"):
        """Load pretrained weights by architecture or exact checkpoint ID.

        With an architecture name, latent_dim defaults to 32. A full ID
        such as "ResidualConv1DAE/latent32_b5" selects a specific run.
        Local files take precedence over cached or downloaded weights.
        """
        registry = cls.list_pretrained()
        key = model_name
        if key not in registry:
            key = next((k for k, r in registry.items() if r["model_name"] == model_name
                        and r["latent_dim"] == (32 if latent_dim is None else latent_dim)
                        and r["default"]), None)
        if key is None or (latent_dim is not None and registry[key]["latent_dim"] != latent_dim):
            raise ValueError("No matching checkpoint. See list_pretrained().")
        row = registry[key]
        paths = [_asset(f"{key}/{file}", row[file]) for file in ("config.json", "best_model.pt")]
        encoder = cls._restore(json.loads(paths[0].read_text(encoding="utf8")), paths[1], device)
        encoder.config["pretrained_id"] = key
        return encoder

    @classmethod
    def _restore(cls, config, weights, device):
        enc = cls(**config, device=device)
        enc.model = build_model(**config)
        enc.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        enc.model.to(enc.device).eval()
        return enc

    @classmethod
    def load(cls, model_dir, device="auto"):
        """Load a local encoder from a directory containing config.json and best_model.pt."""
        path = Path(model_dir)
        return cls._restore(json.loads((path / "config.json").read_text(encoding="utf8")),
                            path / "best_model.pt", device)

    def _check(self):
        if self.model is None:
            raise ValueError("Fit or load an encoder first.")

    def save(self, model_dir):
        """Save the configuration and weights to a user directory.

        Training history is written to history.csv when available.
        """
        self._check()
        path = Path(model_dir).resolve()
        if any(path.is_relative_to(root.resolve()) for root in (_LOCAL, _CACHE)):
            raise ValueError("Save to a user directory outside the official weights.")
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "best_model.pt")
        (path / "config.json").write_text(json.dumps(self.config, indent=2), encoding="utf8")
        if not self.history.empty:
            self.history.to_csv(path / "history.csv", index=False)

    def _waveforms(self, analysis, df):
        if df is None or df.empty:
            raise ValueError("Run filter_events() and check for retained events first.")
        c = self.config
        x, _ = analysis._build_dl_inputs(df, interp_length=c["input_len"], expand=c["expand"],
                                         scale=c["scale"], feature_cols=None)
        if not np.isfinite(x).all():
            raise ValueError("Waveforms contain non-finite values.")
        return torch.from_numpy(x)

    def fit(self, analysis, epochs=100, lr=1e-3, **kwargs):
        """Train from random weights and return the fitted encoder.

        The analysis must contain filtered events and denoised traces.
        Training minimizes mean squared reconstruction error and retains
        the weights with the lowest validation error.

        Keyword arguments
        -----------------
        groups : array-like, optional
            One group ID per filtered event in row order. Omit for a random
            event split. Grouped splitting requires at least two groups.
        validation_split : float
            Fraction of groups or events reserved for validation (default 0.2).
        dataset_ids : array-like, optional
            Source dataset for each filtered event, in row order.
        balanced_sampling : bool
            Sample training events inversely to dataset size. Requires
            dataset_ids. Disabled by default.
        batch_size : int
            Number of events per batch (default 512).
        seed : int
            Random seed for splitting and training (default 42).
        patience : int
            Stop after this many epochs without improvement (default 15).
        """
        return self._train(analysis, False, epochs, lr, **kwargs)

    def finetune(self, analysis, epochs=20, lr=1e-4, **kwargs):
        """Continue reconstruction training and return the updated encoder.

        Requires a fitted or loaded encoder. The same split and sampling
        options as fit are available. Pass groups again for a grouped split.
        The default early stopping patience is five epochs.
        """
        self._check()
        return self._train(analysis, True, epochs, lr, **kwargs)

    def _train(self, analysis, adapt, epochs, lr, batch_size=512, validation_split=0.2,
               groups=None, dataset_ids=None, balanced_sampling=False, seed=42, patience=None):
        df = analysis.filtered_df
        x = self._waveforms(analysis, df)
        if not 0 < validation_split < 1 or epochs < 1 or batch_size < 1 or lr <= 0:
            raise ValueError("Check validation_split, epochs, batch_size and lr.")
        if groups is None:
            train, val = train_test_split(np.arange(len(x)), test_size=validation_split, random_state=seed)
        else:
            split = GroupShuffleSplit(n_splits=1, test_size=validation_split, random_state=seed)
            train, val = next(split.split(x, groups=groups))
        sampler = None
        if balanced_sampling:
            if dataset_ids is None or len(dataset_ids) != len(x):
                raise ValueError("Provide one dataset_id per filtered event.")
            ids = pd.Series(np.asarray(dataset_ids)[train])
            sampler = WeightedRandomSampler(1 / ids.map(ids.value_counts()).to_numpy(), len(train))
        loader = DataLoader(x[train], batch_size=batch_size, shuffle=sampler is None, sampler=sampler)
        valid = DataLoader(x[val], batch_size=batch_size)
        torch.manual_seed(seed)
        model = (deepcopy(self.model) if adapt else build_model(**self.config)).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        patience = patience or (5 if adapt else 15)
        best, rows = float("inf"), []
        for epoch in range(1, epochs + 1):
            model.train()
            total = 0.
            for batch in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                loss = (model(batch)[0] - batch).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * len(batch)
            model.eval()
            with torch.no_grad():
                error = 0.
                for batch in valid:
                    batch = batch.to(self.device)
                    error += (model(batch)[0] - batch).square().sum().item()
                error /= len(val) * x.shape[1]
            if not np.isfinite(error):
                raise ValueError("Non-finite validation error")
            rows.append(dict(epoch=epoch, train_mse=total / len(train), val_mse=error))
            scheduler.step(error)
            if error < best:
                best, best_epoch, state = error, epoch, deepcopy(model.state_dict())
            if epoch - best_epoch >= patience:
                break
        model.load_state_dict(state)
        self.model = model.eval()
        self.history = pd.DataFrame(rows)
        original_run = self.config.pop("run_name", None)
        parent = self.config.pop("pretrained_id", None) or original_run or self.config.get("parent_model")
        self.config.update(best_epoch=best_epoch, best_val_mse=best, lr=lr,
                           dataset_balanced_sampling=balanced_sampling,
                           parent_model=parent if adapt else None,
                           train_config=dict(epochs=epochs, batch_size=batch_size, seed=seed,
                                             validation_split=validation_split, grouped=groups is not None,
                                             finetuned=adapt, patience=patience))
        return self

    @torch.inference_mode()
    def _predict(self, analysis, df, batch_size, output):
        self._check()
        self.model.eval()
        result = []
        for batch in self._waveforms(analysis, df).split(batch_size):
            x = batch.to(self.device)
            rec, z = self.model(x)
            value = z if output == "embedding" else rec
            if output == "error":
                value = (rec - x).square().mean(1)
            result.append(value.cpu().numpy())
        return np.concatenate(result)

    def transform(self, analysis, batch_size=512):
        """Return an array of shape (n_events, latent_dim) in filtered event order."""
        return self._predict(analysis, analysis.filtered_df, batch_size, "embedding")

    def reconstruct(self, analysis, batch_size=512):
        """Return reconstructed waveforms of shape (n_events, input_len) on the input scale."""
        return self._predict(analysis, analysis.filtered_df, batch_size, "reconstruction")

    def reconstruction_error(self, analysis, batch_size=512):
        """Return the mean squared reconstruction error of each filtered event."""
        return self._predict(analysis, analysis.filtered_df, batch_size, "error")

    def _snapshot(self):
        # Keep downstream predictions stable even if the caller fine-tunes again.
        copy = deepcopy(self)
        copy.device = torch.device("cpu")
        copy.model.cpu()
        copy.history = pd.DataFrame()
        return copy
