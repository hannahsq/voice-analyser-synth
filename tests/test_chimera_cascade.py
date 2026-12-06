"""CHIMERA's steady pulse as the cascade's source (D-195: `source_comb.chimera_cascade_table`, `Trajectories.source_coefs`,
`SynthConfig.p_chimera_cascade`)."""

from dataclasses import replace

import numpy as np

from voice_analyser_synth.synth import chimera_source as cs
from voice_analyser_synth.synth import coupling, sampler, source_comb, voice


def _glottis():
    return coupling.sample_glottis(np.random.default_rng(3), 16.0)


def test_table_matches_chimera_comb_at_full_level():
    g = _glottis()
    t = source_comb.chimera_cascade_table(0.5, 0.2, 0.95, g)
    assert t["coefs"].shape == (8, source_comb.CASCADE_K) and np.isfinite(t["coefs"]).all()
    src = cs.ChimeraSource.from_voice(g.pressure / cs.CM_H2O, breathiness=0.2, tension=0.5, body_scale=0.95)
    want = source_comb.chimera_comb(src, g, 40)
    assert np.allclose(20 * np.log10(np.abs(t["coefs"][-1, :40])), want, atol=1e-9)
    # frames between levels interpolate; at a level they reproduce it
    c, te = source_comb.chimera_cascade_frames(t, np.array([1.0, 0.5, 0.0]))
    assert np.allclose(c[0], t["coefs"][-1]) and np.allclose(c[1], t["coefs"][3]) and np.allclose(c[2], t["coefs"][0])
    assert np.allclose(te, [t["te"][-1], t["te"][3], t["te"][0]])


def test_harmonic_path_renders_the_coefficients():
    """With no tract, the cascade's voiced output at a steady f0 has the coefficients' harmonic levels."""
    g = _glottis()
    t = source_comb.chimera_cascade_table(0.3, 0.1, 1.0, g)
    n_ctrl = 801  # 0.8 s
    coefs, te = source_comb.chimera_cascade_frames(t, np.ones(n_ctrl))
    empty = np.zeros((n_ctrl, 0))
    traj = voice.Trajectories(f0=np.full(n_ctrl, 125.0), rd=np.full(n_ctrl, 1.0), voice_amp=np.ones(n_ctrl),
                              whisper_amp=np.zeros(n_ctrl), fric_amp=np.zeros(n_ctrl), poles_f=empty, poles_b=empty,
                              zeros_f=empty, zeros_b=empty, source_coefs=coefs, source_te=te)
    x = voice.synthesize(traj, np.random.default_rng(0))["voiced"]
    seg = x[1280:1280 + 128 * 64]  # 64 periods of 128 samples
    spec = np.abs(np.fft.rfft(seg))[64 * np.arange(1, 21)]
    got = 20 * np.log10(spec / spec[0])
    want = 20 * np.log10(np.abs(coefs[0, :20]) / np.abs(coefs[0, 0]))
    assert np.max(np.abs(got - want)) < 0.05


def test_sampler_option_changes_only_the_source():
    base = replace(sampler.SynthConfig(), duration_s=(1.0, 1.0))
    for p_tube in (0.0, 1.0):
        cfg = replace(base, p_tube=p_tube)
        a = sampler.generate(4, cfg, 41, keep_components=True)
        b = sampler.generate(4, replace(cfg, p_chimera_cascade=1.0), 41, keep_components=True)
        for k in ("formants", "bandwidths", "f0", "voiced", "length_cm"):
            assert np.array_equal(a.labels[k], b.labels[k], equal_nan=True), k
        assert np.isnan(b.labels["rd"]).all() and not np.isnan(a.labels["rd"]).any()
        assert not np.allclose(a.labels["source_h_db40"], b.labels["source_h_db40"])
        assert np.array_equal(b.labels["source_h_db"], b.labels["source_h_db40"][:, :8])
        m = b.meta["chimera_cascade"]
        assert 0.2 <= m["tension"] <= 0.8 and 0.0 <= m["breathiness"] <= 0.5 and "chimera_cascade" not in a.meta
        assert a.meta["jitter"] == b.meta["jitter"] and a.meta["hnr_db"] == b.meta["hnr_db"]
        assert not np.allclose(a.components["voiced"], b.components["voiced"])
    # interactive clips don't take it (and draw nothing for it)
    ci = replace(base, p_tube=1.0, p_interactive=1.0)
    x, y = sampler.generate(4, ci, 41), sampler.generate(4, replace(ci, p_chimera_cascade=1.0), 41)
    assert np.array_equal(x.audio, y.audio) and "chimera_cascade" not in y.meta
