"""D-211: the interactive draw on its own generator, the interactive tube's acoustic labels and the source-length guard.
Each option is off by default; these check what it leaves unchanged and what it changes."""
from dataclasses import replace

import numpy as np
import pytest

from voice_analyser_synth.synth import sampler
from voice_analyser_synth.synth.sampler import SynthConfig

BASE = SynthConfig(p_tube=1.0, duration_s=(1.0, 1.2), acoustic_labels=True)
SEED = 9211


def _same(a, b):
    assert np.array_equal(a.audio, b.audio)
    assert a.labels.keys() == b.labels.keys()
    for k in a.labels:
        np.testing.assert_array_equal(a.labels[k], b.labels[k], err_msg=k)


def _converted(cfg, k=12):
    """The first k indices and whether each is interactive under cfg's own generator."""
    return [(i, sampler._interactive_draw(cfg, SEED, i)) for i in range(k)]


def test_own_rng_off_conversion_reproduces():
    """With the interactive choice in its own generator and p_interactive 0, a clip is the default clip exactly."""
    cfg = replace(BASE, interactive_own_rng=True)
    for i in range(3):
        _same(sampler.generate(i, cfg, SEED), sampler.generate(i, BASE, SEED))


@pytest.mark.slow
def test_own_rng_keeps_every_other_draw():
    """Unconverted clips are B's byte for byte; converted ones keep B's f0, length, targets and duration."""
    cfg = replace(BASE, interactive_own_rng=True, p_interactive=0.5, p_interactive_coupled=1.0)
    draws = _converted(cfg)
    assert any(c for _, c in draws) and not all(c for _, c in draws)
    for i, conv in draws[:6]:
        a, b = sampler.generate(i, cfg, SEED, labels=False), sampler.generate(i, BASE, SEED, labels=False)
        assert a.meta["tube"]["interactive"] == conv
        if not conv:
            assert np.array_equal(a.audio, b.audio)
            continue
        assert len(a.audio) == len(b.audio)
        np.testing.assert_array_equal(a.labels["f0"], b.labels["f0"])
        np.testing.assert_array_equal(a.labels["voiced"], b.labels["voiced"])
        assert a.meta["length_cm"] == b.meta["length_cm"]
        for ta, tb in zip(a.meta["tube"]["targets"], b.meta["tube"]["targets"]):
            assert ta["q1"] == tb["q1"] and ta["q2"] == tb["q2"]


def test_clip_length_inst_under_own_rng():
    cfg = replace(BASE, interactive_own_rng=True, p_interactive=0.5)
    i = next(i for i, c in _converted(cfg, 40) if c)
    np.testing.assert_allclose(sampler.clip_length_inst(i, cfg, SEED),
                               sampler.generate(i, cfg, SEED, labels=False).labels["length_inst_cm"])


@pytest.mark.slow
def test_interactive_acoustic_labels():
    """Labels only: the audio is unchanged; the acoustic formants move from the closed ones, F1 up."""
    cfg = replace(BASE, interactive_own_rng=True, p_interactive=1.0, p_interactive_coupled=1.0)
    on = replace(cfg, interactive_acoustic_labels=True)
    a, b = sampler.generate(0, on, SEED), sampler.generate(0, cfg, SEED)
    assert np.array_equal(a.audio, b.audio)
    np.testing.assert_array_equal(a.labels["formants"], b.labels["formants"])
    np.testing.assert_array_equal(b.labels["formants_acoustic"], b.labels["formants"])  # off: acoustic = closed
    v = a.labels["voiced"]
    fa, fc = a.labels["formants_acoustic"][v], a.labels["formants"][v]
    ok = np.isfinite(fa[:, 0]) & np.isfinite(fc[:, 0])
    assert ok.mean() > 0.9
    assert np.median(fa[ok, 0] / fc[ok, 0]) > 1.0
    d = a.meta["d211"]
    assert d["strength"] > 0 and d["area_mean_cm2"] > 0 and d["shift_cents"][0] > 0
    # without feedback the acoustic labels stay the closed ones
    u = sampler.generate(0, replace(on, interactive_coupled=False), SEED)
    np.testing.assert_array_equal(u.labels["formants_acoustic"], u.labels["formants"])


def test_source_length_guard():
    """The guard moves only the source's anatomy: CHIMERA's body scale and glottis, never the tract's labels."""
    cfg = SynthConfig(duration_s=(1.0, 1.2), p_chimera_cascade=1.0)
    on = replace(cfg, p_source_length_indep=1.0)
    a, b = sampler.generate(1, on, SEED), sampler.generate(1, cfg, SEED)
    ls = a.meta["d211"]["source_length_cm"]
    assert ls is not None and 10.0 <= ls <= 20.0
    # the glottis scales with the length (the body scale is clipped at both ends, so may not move)
    assert a.meta["chimera_cascade"]["glottis"]["length_cm"] != b.meta["chimera_cascade"]["glottis"]["length_cm"]
    for k in ("formants", "bandwidths", "f0", "length_cm"):
        np.testing.assert_array_equal(a.labels[k], b.labels[k], err_msg=k)
    # at 0 nothing is drawn and the clip is the default's
    _same(sampler.generate(1, replace(cfg, p_source_length_indep=0.0), SEED), b)
