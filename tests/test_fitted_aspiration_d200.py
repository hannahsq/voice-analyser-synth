"""D-200: the fitted aspiration's Rd and Ra terms, and the adopted preset."""

from dataclasses import replace

import numpy as np

from voice_analyser_synth.synth import sampler



def test_zero_slopes_are_d198_and_level_terms_shift_by_their_size():
    base = replace(sampler.SynthConfig(), aspiration_model="fitted", duration_s=(1.0, 1.0))
    a = sampler.generate(10, base, 31, keep_components=True)
    b = sampler.generate(10, replace(base, asp_fit_timing_slopes=(0.0, 0.0, 0.0, 0.0), asp_fit_level_slopes=(0.0, 0.0)), 31,
                         keep_components=True)
    assert np.array_equal(a.audio, b.audio)
    # a level slope only moves the level, by slope x (Rd - 1.5), with the timing unchanged
    c = sampler.generate(10, replace(base, asp_fit_level_slopes=(6.0, 0.0)), 31, keep_components=True)
    ratio = np.sum(c.components["aspiration"] ** 2) / np.sum(a.components["aspiration"] ** 2)
    assert 0.0 < ratio and abs(10 * np.log10(ratio)) > 0.01
    assert np.allclose(c.components["aspiration"] / np.sqrt(ratio), a.components["aspiration"], atol=1e-9)


def test_preset_runs_and_is_quieter_than_the_d199_law():
    cfg = replace(sampler.SynthConfig(), aspiration_model="fitted", duration_s=(1.0, 1.0), **sampler.ASP_FIT_D200)
    c = sampler.generate(10, cfg, 31, keep_components=True)
    assert np.any(c.components["aspiration"])
    loud = replace(cfg, asp_fit_level=(cfg.asp_fit_level[0] + 7.52,) + tuple(cfg.asp_fit_level[1:]))
    d = sampler.generate(10, loud, 31, keep_components=True)
    gap = 10 * np.log10(np.sum(d.components["aspiration"] ** 2) / np.sum(c.components["aspiration"] ** 2))
    assert abs(gap - 7.52) < 0.01
