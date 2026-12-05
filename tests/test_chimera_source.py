import numpy as np

from voice_analyser_synth.synth import chimera_source as cs


def test_from_voice_defaults_match_chimera():
    s = cs.ChimeraSource.from_voice()  # CHIMERA's DEFAULT_SOURCE, adult male body
    assert np.isclose(s.amplitude, 0.17) and np.isclose(s.open_quotient, 0.60) and np.isclose(s.skew, 0.64)
    assert np.isclose(s.closure_sharpness, 0.2) and np.isclose(s.chink, 0.0125) and np.isclose(s.abduction, 0.00225)
    assert np.isclose(s.effort, 0.5) and np.isclose(s.jitter, 0.00455) and np.isclose(s.shimmer, 0.042)


def test_shape_is_continuous_and_closes():
    for sharp in (0.0, 0.2, 1.0):
        ph = np.linspace(0, 0.999, 20001)
        y = np.array([cs._shape(p, 0.6, 0.64, sharp) for p in ph])
        assert y[0] == 0.0 and np.isclose(y.max(), 1.0, atol=1e-6)
        assert np.abs(np.diff(y)).max() < 1e-3  # no steps, at the closure either
        assert np.all(y[ph >= 0.6] == 0.0)


def test_steady_track_is_periodic_with_its_open_quotient():
    fs, f0 = 16000.0, 16000.0 / 105
    s = cs.ChimeraSource.from_voice(8.0).steady()
    r = cs.area_track(np.full(16000, f0), 8.0 * cs.CM_H2O, s, fs)
    a = r["area"][8000:]
    assert np.allclose(a[:-105], a[105:], atol=1e-9)
    floor = s.abduction + s.chink
    assert np.isclose(a.min(), floor, rtol=1e-6)
    assert np.isclose(a.max(), floor + s.amplitude * (0.45 + 0.75 * s.effort), rtol=1e-3)
    assert abs(np.mean(a > floor + 1e-9) - s.open_quotient) < 0.02


def test_gate_stays_shut_below_threshold():
    s = cs.ChimeraSource.from_voice(8.0).steady()
    r = cs.area_track(np.full(8000, 120.0), 1.5 * cs.CM_H2O, s)
    assert r["voicing"].max() < 1e-6
    assert np.allclose(r["area"][4000:], s.abduction + s.chink)
