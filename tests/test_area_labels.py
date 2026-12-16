"""Area labels (`SynthConfig.area_label_points`, after voice-analyser's D-266): per frame, the interactive tube's
rendered glottal area over the cycle containing the frame. Off by default; labels only."""
import json
from dataclasses import replace

import numpy as np
import pytest

from voice_analyser_synth.synth import sampler
from voice_analyser_synth.synth.sampler import SynthConfig, area_cycles

SEED = 9266
K = 64
TUBE = SynthConfig(p_tube=1.0, p_interactive=1.0, duration_s=(1.0, 1.2), acoustic_labels=True)
CASCADE = SynthConfig(p_tube=0.0, duration_s=(1.0, 1.2), acoustic_labels=True)


def _same_except_area(a, b):
    assert np.array_equal(a.audio, b.audio)
    assert set(a.labels) - {"area_cycle"} == set(b.labels)
    for k in b.labels:
        np.testing.assert_array_equal(a.labels[k], b.labels[k], err_msg=k)
    meta = lambda c: json.dumps({k: v for k, v in c.meta.items() if k != "config"}, sort_keys=True, default=str)  # noqa: E731
    assert meta(a) == meta(b)  # as JSON: NaN values compare equal


def test_area_cycles_on_a_known_track():
    """A cosine area on a steady phase: each frame's label is that cosine at the k phases."""
    fs, f0, n = 16000, 123.0, 16000
    ph = np.arange(n) * f0 / fs + 0.3
    area = 0.1 + 0.05 * np.cos(2 * np.pi * ph)
    at = np.arange(0, n, 160)
    voiced = np.ones(len(at), bool)
    voiced[5] = False
    lab = area_cycles(area, ph, at, voiced, K)
    want = 0.1 + 0.05 * np.cos(2 * np.pi * np.arange(K) / K)
    inside = np.isfinite(lab).all(1)
    assert lab.shape == (len(at), K) and lab.dtype == np.float32
    assert not inside[0] and not inside[5]  # the partial first cycle; unvoiced
    assert inside.sum() >= len(at) - 4
    np.testing.assert_allclose(lab[inside], np.broadcast_to(want, lab[inside].shape), atol=2e-4)


def test_off_by_default():
    assert SynthConfig().area_label_points == 0
    assert "area_cycle" not in sampler.generate(0, TUBE, SEED).labels


@pytest.mark.parametrize("cfg", [TUBE, CASCADE], ids=["interactive", "cascade"])
def test_labels_only(cfg):
    """With the label on, the audio, every other label and the meta are the clip's without it."""
    a = sampler.generate(1, replace(cfg, area_label_points=K), SEED)
    b = sampler.generate(1, cfg, SEED)
    _same_except_area(a, b)
    lab = a.labels["area_cycle"]
    assert lab.shape == (len(a.labels["t"]), K)
    if cfg is CASCADE:
        assert np.isnan(lab).all()
        return
    assert a.meta["tube"]["interactive"]
    v = a.labels["voiced"]
    ok = np.isfinite(lab).all(1)
    assert not ok[~v].any()
    assert ok[v].mean() > 0.9
    peak = a.meta["tube"]["glottis"]["peak_area_cm2"]
    assert np.nanmax(lab) <= peak * 1.01 and np.nanmin(lab) >= 0
    # each labelled cycle opens and closes: a range of at least half its own peak
    rng_ = np.nanmax(lab[ok], 1) - np.nanmin(lab[ok], 1)
    assert np.median(rng_ / np.nanmax(lab[ok], 1)) > 0.5


def test_with_d211_acoustic_labels():
    """Sharing D-211's area capture leaves its acoustic labels unchanged."""
    cfg = replace(TUBE, interactive_acoustic_labels=True)
    a = sampler.generate(2, replace(cfg, area_label_points=K), SEED)
    b = sampler.generate(2, cfg, SEED)
    _same_except_area(a, b)
