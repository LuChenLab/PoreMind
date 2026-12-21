import hashlib

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from poremind import PoreMindWaveformEncoder as Encoder, create_analysis_object
from poremind import encoder as module
from poremind.autoencoders import MODEL_REGISTRY


@pytest.fixture
def events():
    analysis = create_analysis_object({})
    x = np.random.default_rng(123).normal(45, 2, 2050)
    analysis.denoised["t"] = x
    starts = np.arange(10, 2010, 100)
    analysis.filtered_df = pd.DataFrame(dict(trace_id="t", start_idx=starts, end_idx=starts+80,
                                             global_baseline=80., sample_id=starts // 500),
                                        index=starts[::-1])
    return analysis


@pytest.mark.parametrize("name", MODEL_REGISTRY)
def test_training(events, name, tmp_path):
    encoder = Encoder(name, latent_dim=8, device="cpu")
    encoder.fit(events, epochs=1, groups=events.filtered_df.sample_id, batch_size=8,
                balanced_sampling=True, dataset_ids=events.filtered_df.sample_id)
    before = encoder.transform(events)
    assert before.shape == (20, 8)
    encoder.save(tmp_path)
    loaded = Encoder.load(tmp_path, device="cpu")
    np.testing.assert_allclose(before, loaded.transform(events))
    loaded.finetune(events, epochs=1)
    assert not np.array_equal(loaded.transform(events), before)
    assert np.isfinite(loaded.reconstruction_error(events)).all()
    assert loaded.reconstruct(events).shape == (20, 100)


def test_official_catalog(events):
    registry = Encoder.list_pretrained()
    assert len(registry) == 66
    assert len({(r["model_name"], r["latent_dim"]) for r in registry.values() if r["default"]}) == 30
    for key, record in registry.items():
        path = module._LOCAL / key
        for name in ("config.json", "best_model.pt"):
            assert hashlib.sha256((path / name).read_bytes()).hexdigest() == record[name]
        enc = Encoder.from_pretrained(key, device="cpu")
        assert enc.transform(events).shape == (20, record["latent_dim"])
    assert Encoder.from_pretrained("ResidualConv1DAE").config["num_blocks"] == 3


def test_cache(events, monkeypatch, tmp_path):
    source = module._LOCAL
    calls = []

    def download(url, timeout):
        calls.append(url)
        return (source / url.removeprefix(module._URL)).open("rb")

    monkeypatch.setattr(module, "_LOCAL", tmp_path / "empty")
    monkeypatch.setattr(module, "_CACHE", tmp_path / "cache")
    monkeypatch.setattr(module, "urlopen", download)
    a = Encoder.from_pretrained("LinearAE", device="cpu")
    b = Encoder.from_pretrained("LinearAE", device="cpu")
    assert len(calls) == 3
    np.testing.assert_allclose(a.transform(events), b.transform(events))
    (module._CACHE / a.config["pretrained_id"] / "best_model.pt").write_bytes(b"bad")
    Encoder.from_pretrained("LinearAE")
    assert len(calls) == 4


def test_alignment(events):
    idx = events.filtered_df.index.copy()
    enc = Encoder.from_pretrained("ResidualConv1DAE", device="cpu")
    cols = events.add_embeddings(enc)
    assert events.filtered_df.index.equals(idx)
    np.testing.assert_allclose(events.filtered_df[cols], enc.transform(events))
    events.add_embeddings(Encoder.from_pretrained("LinearAE", 8))
    assert "AE_9" not in events.filtered_df
    assert len(events.do_pca(feature_cols=cols[:8])) == len(idx)

def test_ui_sources(events, tmp_path, monkeypatch):
    from ui.controller import AnalysisController
    monkeypatch.chdir(tmp_path)
    ctl = AnalysisController()
    ctl.session.analysis = events
    df = ctl.add_embeddings("Train", "LinearAE", 8, "", False, 1, "user")
    assert df[ctl.session.embedding_cols].shape == (20, 8)
    ctl.add_embeddings("Local", "", 8, "ui_exports/encoders/user", True, 1, "adapted")
    assert (tmp_path / "ui_exports/encoders/adapted/best_model.pt").is_file()
    ctl.add_embeddings("Official", "Conv1DAE", 16, "", False, 1, "")
    assert len(ctl.session.embedding_cols) == 16
    ctl.export_analysis_script(tmp_path / "rerun.py")
    assert (tmp_path / "rerun_encoder/config.json").is_file()
    assert "analysis.add_embeddings(encoder)" in (tmp_path / "rerun.py").read_text()


def test_guardrails(events):
    with pytest.raises(ValueError, match="Fit or load"):
        Encoder().finetune(events)
    with pytest.raises(ValueError, match="No matching"):
        Encoder.from_pretrained("unknown")
    with pytest.raises(ValueError, match="dataset_id"):
        Encoder().fit(events, balanced_sampling=True)
    events.filtered_df = None
    with pytest.raises(ValueError, match="filter_events"):
        Encoder().fit(events)
