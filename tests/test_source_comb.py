"""D-189: the harmonic-comb source label for area-driven sources (`source_comb`) and its use in `kl_set`."""

from dataclasses import replace

import numpy as np
import pytest

from voice_analyser_synth.synth import chimera_source as cs
from voice_analyser_synth.synth import coupling, glottal, kl, kl_set, sampler, source_comb, tube


def _glottis(gap_offset: float | None = None):
    g = coupling.sample_glottis(np.random.default_rng(0), 15.0)
    return g if gap_offset is None else replace(g, gap_offset=gap_offset)


def _levels(e: np.ndarray, period: int, k_max: int) -> np.ndarray:
    """Harmonic levels (dB re H1) of a whole number of periods."""
    c = np.abs(np.fft.rfft(e))[len(e) // period::len(e) // period][:k_max]
    return 20 * np.log10(c / c[0])


@pytest.mark.parametrize("rd", [0.6, 1.0, 1.5, 2.0])  # on the LF-derived area's 0.05 Rd grid
def test_lf_area_rule_reproduces_lf_table_without_the_gap(rd):
    """The LF-derived area was built so its uncoupled flow is LF's (D-187): with no closed-phase gap, the rule's comb
    is LF's own table, absolute levels included (main excitation 1)."""
    got = source_comb.lf_area_comb(rd, _glottis(gap_offset=-1.0), k_max=20)
    want = 20 * np.log10(np.abs(glottal.source_coefficients(np.array(rd), 20)))
    assert np.abs(got - want).max() < 0.05


def test_chimera_comb_matches_kl_uncoupled_flow():
    """The label is the uncoupled source: KL's waveguide with coupling off, driven by CHIMERA's steady area (jitter,
    shimmer and drift off), gives a flow whose harmonics (re H1) are the comb's."""
    g = _glottis()
    src = replace(cs.ChimeraSource.from_voice(g.pressure / cs.CM_H2O, breathiness=0.3, tension=0.6),
                  jitter=0.0, shimmer=0.0, drift=0.0)
    n, per = 8000, 128  # 125 Hz at 16 kHz
    area = cs.area_track(np.full(n, 16000.0 / per), g.pressure, src, 16000.0)["area"]
    shape = tube.TubeShape(np.full(40, 3.0), np.full(40, kl.section_length()))
    ug = kl.render([shape] * (n // kl.HOP + 1), area, g.pressure, g.depth_cm, g.length_cm, coupled=False)["ug"]
    seg = ug[-per * 20:].astype(float)
    k = np.fft.rfftfreq(len(seg)) * 2j * np.pi  # the ideal derivative (a difference droops at high harmonics)
    e = np.fft.irfft(np.fft.rfft(seg) * k, len(seg))
    got = _levels(e, per, 20)
    want = source_comb.chimera_comb(src, g, 20)
    assert np.abs(got - (want - want[0])).max() < 0.5


@pytest.mark.slow
def test_chimera_pulse_off_leaves_the_clip_and_on_changes_only_the_source():
    cfg = replace(kl_set.KLSetConfig(), p_chimera_pulse=0.0)  # the Rosenberg / LF mix (the default before D-189)
    a = kl_set.generate(1, cfg, seed=3)
    b = kl_set.generate(1, replace(cfg, chimera_tension=(0.9, 0.9)), seed=3)
    assert np.array_equal(a.audio, b.audio)
    c = kl_set.generate(1, replace(cfg, p_chimera_pulse=1.0), seed=3)
    assert c.meta["kl"]["pulse"] == "chimera" and set(c.meta["kl"]["chimera"]) == {"tension", "breathiness", "body_scale"}
    assert not np.array_equal(a.audio, c.audio)
    # the clip's other draws stay: same tract, phrasing and f0 labels
    for key in ("f0", "voiced", "formants", "length_cm"):
        assert np.array_equal(a.labels[key], c.labels[key], equal_nan=True), key
    assert np.isnan(c.labels["rd"]).all() and not np.isnan(a.labels["rd"]).any()
    for clip in (a, c):
        s40 = clip.labels["source_h_db40"]
        assert s40.shape == (len(clip.labels["t"]), 40) and np.isfinite(s40).all()
        assert np.array_equal(clip.labels["source_h_db"], s40[:, :8])
    assert not np.allclose(a.labels["source_h_db40"], c.labels["source_h_db40"])


def test_rosenberg_comb_follows_the_closure_draw():
    """D-190: the interactive tube's closure-depth draw (`interactive_closure`) sharpens the closure, so the comb's
    upper harmonics rise against the plain Rosenberg pulse's."""
    g = _glottis()
    plain, sharp = source_comb.rosenberg_comb(1.0, 1.5, g), source_comb.rosenberg_comb(1.0, 1.5, g, closure=3.0)
    assert (sharp[19:] - sharp[0]).mean() > (plain[19:] - plain[0]).mean() + 1.0


def _tube_cfg(**kw):
    return replace(sampler.SynthConfig(), p_tube=1.0, p_interactive=1.0, **kw)


def test_cascade_clips_get_lf_table_to_h40():
    c = sampler.generate(0, replace(sampler.SynthConfig(), p_tube=0.0), seed=4)
    s40 = c.labels["source_h_db40"]
    assert s40.shape == (len(c.labels["t"]), 40) and np.isfinite(s40).all()
    assert np.array_equal(s40[:, :8], c.labels["source_h_db"])


def test_tube_chimera_pulse_off_leaves_the_clip_and_on_changes_only_the_source():
    a = sampler.generate(2, _tube_cfg(), seed=5)
    b = sampler.generate(2, _tube_cfg(p_chimera_pulse=0.0, chimera_tension=(0.9, 0.9)), seed=5)
    assert np.array_equal(a.audio, b.audio)
    c = sampler.generate(2, _tube_cfg(p_chimera_pulse=1.0), seed=5)
    assert a.meta["tube"]["pulse"] in ("rosenberg", "lf") and c.meta["tube"]["pulse"] == "chimera"
    assert set(c.meta["tube"]["chimera"]) == {"tension", "breathiness", "body_scale"}
    assert not np.array_equal(a.audio, c.audio)
    for key in ("f0", "voiced", "formants", "length_cm"):
        assert np.array_equal(a.labels[key], c.labels[key], equal_nan=True), key
    assert np.isnan(c.labels["rd"]).all() and not np.isnan(a.labels["rd"]).any()
    for clip in (a, c):
        s40 = clip.labels["source_h_db40"]
        assert s40.shape == (len(clip.labels["t"]), 40) and np.isfinite(s40).all()
        assert np.array_equal(clip.labels["source_h_db"], s40[:, :8])
