"""LF off Fant's line in the area pulses, and the turbulence on any pulse (D-199)."""

from dataclasses import replace

import numpy as np

from voice_analyser_synth.synth import glottal, interactive, kl_set, sampler, source_comb
from voice_analyser_synth.synth.coupling import Glottis

G = Glottis(peak_area_cm2=0.15, gap_offset=0.0, length_cm=1.4, depth_cm=0.3, pressure=8000.0, sub_scale=1.0)


def test_factors_of_one_are_the_line_and_rg_moves_the_peak():
    ph = np.arange(2048) / 2048
    a0 = interactive.lf_area_pulse(ph, 1.2, G)
    assert np.array_equal(interactive.lf_area_pulse(ph, 1.2, G, (1.0, 1.0, 1.0)), a0)
    a1 = interactive.lf_area_pulse(ph, 1.2, G, (1.0, 1.25, 1.0))  # Rg up: the flow (and area) peaks earlier
    assert ph[a1.argmax()] < ph[a0.argmax()] - 0.03


def test_offline_area_passes_the_free_lf_flow():
    ph = np.arange(2048) / 2048
    f = (2.0, 0.9, 1.3)
    area = G.peak_area_cm2 * interactive.lf_area_pulse(ph, 1.0, G, f)
    u = source_comb.flow_from_area(area, G.pressure, G.depth_cm, G.length_cm)
    lf = np.cumsum(glottal._waveform(glottal.lf_constants(*glottal.lf_offline(1.0, *f)), 2048))
    lf = np.maximum(lf - min(lf[0], lf[-1]), 0.0)
    assert np.max(np.abs(u / u.max() - lf / lf.max())) < 0.01


def test_draws_are_in_range_valid_and_only_when_asked():
    cfg = sampler.SynthConfig()
    assert sampler.draw_lf_offline(cfg, 1, 2, np.array([1.0])) is None
    cfg = replace(cfg, p_lf_offline=0.5)
    rd = np.linspace(0.3, 2.7, 50)
    draws = [sampler.draw_lf_offline(cfg, 1, i, rd) for i in range(200)]
    assert draws[3] == sampler.draw_lf_offline(cfg, 1, 3, rd)
    for d in draws:
        assert glottal.lf_offline_valid(rd, *d)
        for x, (lo, hi) in zip(d, (cfg.lf_offline_ra, cfg.lf_offline_rg, cfg.lf_offline_rk)):
            assert x == 1.0 or lo <= x <= hi
    share = np.mean([[x != 1.0 for x in d] for d in draws], 0)
    assert np.all((share > 0.3) & (share < 0.7))


def test_sampler_and_kl_wiring():
    base = replace(sampler.SynthConfig(), p_tube=1.0, p_interactive=1.0, p_lf_pulse=1.0, duration_s=(1.0, 1.0))
    a = sampler.generate(1, base, 21)
    b = sampler.generate(1, replace(base, p_lf_offline=1.0), 21)
    assert "lf_offline" in b.meta and "lf_offline" not in a.meta and not np.allclose(a.audio, b.audio)
    # the tube's turbulence on a Rosenberg clip replaces its aspiration
    ros = replace(sampler.SynthConfig(), p_tube=1.0, p_interactive=1.0, duration_s=(1.0, 1.0),
                  interactive_chimera_noise_gain=1e-5, interactive_turbulence_any_pulse=True)
    c = sampler.generate(1, ros, 21, keep_components=True)
    assert c.meta["tube"]["pulse"] == "rosenberg" and "turbulence_any_pulse" in c.meta
    assert not np.any(c.components["aspiration"]) and np.any(c.components["voiced"])
    # KL: LF pulse with turbulence, aspiration off; off by default
    kc = kl_set.KLSetConfig(synth=replace(sampler.SynthConfig(), p_tube=1.0, duration_s=(1.0, 1.0), p_lf_offline=1.0),
                            p_chimera_pulse=0.0, p_lf_pulse=1.0, turbulence_any_pulse=True)
    k = kl_set.generate(1, kc, 21, keep_components=True, labels=False)
    assert k.meta["kl"]["pulse"] == "lf" and k.meta["kl"].get("turbulence_any_pulse") and "lf_offline" in k.meta["kl"]
    assert not np.any(k.components["aspiration"])
