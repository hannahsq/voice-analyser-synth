"""The cascade's aspiration fitted to the turbulence in KL and the tube (D-198: `SynthConfig.aspiration_model`)."""

from dataclasses import replace

import numpy as np
from scipy.signal import butter, sosfilt

from voice_analyser_synth.synth import sampler, voice




def test_shape_power_matches_the_fit_formula():
    f = np.array([0.0, 100.0, 1000.0, 1726.0, 4000.0])
    p = voice.fitted_shape_power(f, 1726.0, 9539.0, -6.0)
    assert p[0] == 0.0 and np.isclose(p[3] / ((1 / 2) / (1 + (1726 / 9539) ** 4) * (1.726) ** (-6 / (10 * np.log10(2)))), 1.0)
    assert np.all(np.diff(p[1:4]) > 0)  # rising through the high-pass corner


def test_fitted_option_changes_only_the_aspiration_and_meets_its_level():
    base = replace(sampler.SynthConfig(), duration_s=(1.0, 1.0), hnr_db=(10.0, 20.0))
    for p_tube in (0.0, 1.0):
        cfg = replace(base, p_tube=p_tube)
        a = sampler.generate(6, cfg, 47, keep_components=True)
        b = sampler.generate(6, replace(cfg, aspiration_model="fitted"), 47, keep_components=True)
        for k in set(a.components) - {"aspiration", "total"}:
            assert np.array_equal(a.components[k], b.components[k]), k
        for k in a.labels:
            assert np.array_equal(a.labels[k], b.labels[k], equal_nan=True), k
        assert not np.allclose(a.components["aspiration"], b.components["aspiration"])
        e = b.meta["fitted_aspiration"]["e_db"]
        # zero deviation and twice the intercept move the level by exactly the difference (the scale is set by the law)
        c0 = sampler.generate(6, replace(cfg, aspiration_model="fitted", asp_fit_level=(-14.12, -10.73, 8.68, 0.0)), 47,
                              keep_components=True)
        c1 = sampler.generate(6, replace(cfg, aspiration_model="fitted", asp_fit_level=(-8.12, -10.73, 8.68, 0.0)), 47,
                              keep_components=True)
        r = np.sum(c1.components["aspiration"] ** 2) / np.sum(c0.components["aspiration"] ** 2)
        assert np.isclose(10 * np.log10(r), 6.0, atol=1e-6)
        rb = np.sum(b.components["aspiration"] ** 2) / np.sum(c0.components["aspiration"] ** 2)
        assert np.isclose(10 * np.log10(rb), e, atol=1e-6)
    # interactive clips don't take it; an unknown model is refused
    ci = replace(base, p_tube=1.0, p_interactive=1.0)
    x, y = sampler.generate(6, ci, 47), sampler.generate(6, replace(ci, aspiration_model="fitted"), 47)
    assert np.array_equal(x.audio, y.audio)
    try:
        sampler.generate(6, replace(base, aspiration_model="nope"), 47)
        raise AssertionError("an unknown aspiration model was accepted")
    except ValueError:
        pass
