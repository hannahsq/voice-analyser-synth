"""CHIMERA's glottal turbulence without a loop, as the cascade's aspiration (D-197: `turbulence`, `voice.synthesize`
turbulence, `SynthConfig.p_turbulence_aspiration`)."""

from dataclasses import replace

import numpy as np

from voice_analyser_synth.synth import sampler, turbulence


def test_band_noise_is_kls_recursion():
    n, fs, seed = 4000, 16000.0, 5
    got = turbulence.band_noise(n, seed, fs)
    w = np.random.default_rng(seed).uniform(-1.0, 1.0, n) * 1.732
    a, b = np.exp(-2 * np.pi * 300 / fs), 1 - np.exp(-2 * np.pi * 3500 / fs)
    hp = l1 = l2 = 0.0
    want = np.empty(n)
    for t in range(n):
        hp += (1 - a) * (w[t] - hp)
        l1 += b * ((w[t] - hp) - l1)
        l2 += b * (l1 - l2)
        want[t] = l2
    assert np.allclose(got, want, rtol=1e-10, atol=1e-12)


def test_gate_and_pressure_noise():
    assert turbulence.gate(np.array([0.0, 1000.0, 1800.0]))[:3].max() == 0.0
    g = turbulence.gate(np.array([3000.0, 1e6]))
    assert g[0] > 0 and g[1] < turbulence.RE_SAT ** 2  # saturates
    area = np.r_[np.zeros(100), np.full(900, 0.1)]
    flow = np.r_[np.zeros(100), np.full(900, 500.0)]
    p1 = turbulence.pressure_noise(area, flow, 1e-5, 3)
    assert not np.any(p1[:100]) and np.any(p1[100:])
    assert np.allclose(turbulence.pressure_noise(area, flow, 2e-5, 3), 2 * p1)


def test_sampler_option_changes_only_the_aspiration():
    base = replace(sampler.SynthConfig(), duration_s=(1.0, 1.0), hnr_db=(10.0, 20.0))
    for p_tube in (0.0, 1.0):
        cfg = replace(base, p_tube=p_tube)
        a = sampler.generate(5, cfg, 43, keep_components=True)
        b = sampler.generate(5, replace(cfg, p_turbulence_aspiration=1.0), 43, keep_components=True)
        c = sampler.generate(5, replace(cfg, p_turbulence_aspiration=1.0, turbulence_aspiration_gain=2 * cfg.turbulence_aspiration_gain),
                             43, keep_components=True)
        assert np.array_equal(a.components["voiced"], b.components["voiced"])
        for k in set(a.components) - {"aspiration", "total"}:
            assert np.array_equal(a.components[k], b.components[k]), k
        for k in a.labels:
            assert np.array_equal(a.labels[k], b.labels[k], equal_nan=True), k
        assert not np.allclose(a.components["aspiration"], b.components["aspiration"])
        assert np.allclose(c.components["aspiration"], 2 * b.components["aspiration"])
        assert np.any(b.components["aspiration"])
        m = b.meta["turbulence_aspiration"]
        assert m["gain"] == cfg.turbulence_aspiration_gain and "turbulence_aspiration" not in a.meta
    # with CHIMERA's pulse (D-195) the noise follows CHIMERA's area and glottis
    cc = replace(base, p_chimera_cascade=1.0, p_turbulence_aspiration=1.0)
    d = sampler.generate(5, cc, 43, keep_components=True)
    assert d.meta["turbulence_aspiration"]["glottis"] == d.meta["chimera_cascade"]["glottis"] and np.any(d.components["aspiration"])
    # interactive clips don't take it
    ci = replace(base, p_tube=1.0, p_interactive=1.0)
    x, y = sampler.generate(5, ci, 43), sampler.generate(5, replace(ci, p_turbulence_aspiration=1.0), 43)
    assert np.array_equal(x.audio, y.audio) and "turbulence_aspiration" not in y.meta
