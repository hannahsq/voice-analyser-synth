"""D-196 stage 2's synth options: Rosenberg's pulse on the cascade, the fitted aspiration per source, KL's CHIMERA pulse
with the classic aspiration, and the pre-D-187 LF solve."""

from dataclasses import replace

import numpy as np

from voice_analyser_synth.synth import interactive, kl_set, sampler, source_comb
from voice_analyser_synth.synth.coupling import Glottis

G = Glottis(peak_area_cm2=0.15, gap_offset=0.0, length_cm=1.4, depth_cm=0.3, pressure=8000.0, sub_scale=1.0)
BASE = replace(sampler.SynthConfig(), p_tube=0.0, duration_s=(1.0, 1.0))


def test_legacy_solve_differs_only_near_closure():
    ph = np.arange(4096) / 4096
    a, b = interactive.lf_area_pulse(ph, 1.2, G), interactive.lf_area_pulse(ph, 1.2, G, legacy=True)
    assert not np.array_equal(a, b) and np.max(np.abs(a - b)[a > 0.3]) < 1e-6
    assert np.max(b[a < 0.002]) > 0.01  # the unconverged areas D-187 fixed


def test_rosenberg_cascade_source_and_its_fitted_aspiration():
    a = sampler.generate(1, BASE, 41, keep_components=True)
    b = sampler.generate(1, replace(BASE, p_rosenberg_cascade=1.0), 41, keep_components=True)
    assert "rosenberg_cascade" in b.meta and "rosenberg_cascade" not in a.meta
    assert not np.allclose(a.components["voiced"], b.components["voiced"])
    assert np.array_equal(a.labels["voiced"], b.labels["voiced"])  # draws stay
    c = sampler.generate(1, replace(BASE, p_rosenberg_cascade=1.0, aspiration_model="fitted", asp_fit_source_presets=True),
                         41, keep_components=True)
    assert c.meta["fitted_aspiration"]["source"] == "rosenberg" and np.any(c.components["aspiration"])
    d = sampler.generate(1, replace(BASE, p_chimera_cascade=1.0, aspiration_model="fitted", asp_fit_source_presets=True),
                         41, keep_components=True)
    assert d.meta["fitted_aspiration"]["source"] == "chimera"
    # an LF clip with presets on keeps the asp_fit_* fields (no source key)
    e = sampler.generate(1, replace(BASE, aspiration_model="fitted", asp_fit_source_presets=True), 41)
    assert "source" not in e.meta["fitted_aspiration"]


def test_flow_periods_peak_one():
    gr = source_comb.rosenberg_flow_period(1.2, 1.4, G)
    gc = source_comb.chimera_flow_period(0.5, 0.15, 1.0, G)
    for g in (gr, gc):
        assert abs(g.max() - 1.0) < 1e-12 and g.min() >= 0.0


def test_kl_chimera_with_classic_aspiration():
    kc = kl_set.KLSetConfig(synth=replace(sampler.SynthConfig(), p_tube=1.0, duration_s=(1.0, 1.0)), chimera_turbulence=False)
    k = kl_set.generate(1, kc, 21, keep_components=True, labels=False)
    assert k.meta["kl"]["pulse"] == "chimera" and k.meta["kl"]["chimera_turbulence"] is False
    assert np.any(k.components["aspiration"])
