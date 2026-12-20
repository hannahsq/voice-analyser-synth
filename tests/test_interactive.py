"""Interactive glottal source (synth.interactive, D-026)."""

import numpy as np
import pytest

from voice_analyser_synth.synth import interactive as it
from voice_analyser_synth.synth import tube
from voice_analyser_synth.synth.coupling import Glottis

FS = 16000


@pytest.fixture(scope="module")
def shape():
    return tube.build_shape(*tube.STORY_VOWELS["A"], 17.5)


@pytest.fixture(scope="module")
def resp(shape):
    return it.tract_responses(shape, FS)


def _area(n, f0=120.0, oq=0.6, gap=0.0, peak=0.12):
    return peak * it.area_pulse(np.arange(n) * f0 / FS, oq, 1.3, gap)


def _render(area, resp, g, coupled=True):
    nb = len(area) // 16 + 1
    return it.render(area, [resp], np.zeros(nb, int), np.zeros(nb), g, coupled=coupled)


def test_impulse_responses_match_the_tube(shape, resp):
    f = np.fft.rfftfreq(4096, 1 / FS)
    zf, hf = it.tract_frequency_responses(shape, f)
    band = (f > 50) & (f < 7000)
    ht = np.fft.rfft(resp.h, 4096)
    assert np.max(np.abs(20 * np.log10(np.abs(ht[band]) / np.abs(hf[band])))) < 0.1
    zt = np.fft.rfft(resp.z, 4096)
    assert np.max(np.abs(zt[band] - zf[band])) < 0.01 * np.abs(zf[band]).max()
    # the transfer is the one the labels come from: 1 at DC, peaks at the tube's poles
    F, _ = tube.poles(shape)
    assert abs(np.abs(hf[1]) - 1.0) < 0.05
    assert abs(f[band][np.argmax(np.abs(hf[band]) * (f[band] < 1000))] - F[0]) < 2 * (f[1] - f[0])


def test_uncoupled_flow_is_bernoulli_through_the_area(resp):
    g = Glottis(0.12, 0.0, 1.4, 1e-4, 8000.0, 1.0)  # a thin glottis: inertance and viscosity negligible
    area = _area(FS // 4)
    u = _render(area, resp, g, coupled=False)["flow"]
    assert np.allclose(u, area * np.sqrt(2 * 8000.0 / it.RHO), rtol=0.02, atol=1.0)


def test_interaction_lowers_and_skews_the_flow(resp):
    g = Glottis(0.12, 0.0, 1.4, 0.3, 8000.0, 1.0)
    area = _area(FS)
    per = FS // 120
    out = {c: _render(area, resp, g, coupled=c)["flow"][FS // 2:] for c in (False, True)}
    a = area[FS // 2:]
    lag = {c: np.median([np.argmax(u[k * per:(k + 1) * per]) - np.argmax(a[k * per:(k + 1) * per]) for k in range(20)])
           for c, u in out.items()}
    assert out[True].max() < 0.9 * out[False].max()  # the tract's inertive load limits the flow
    assert lag[True] > lag[False] + 5  # and delays its peak (skewing; about 0.8 ms here)
    # formant ripple: the coupled flow's open phase carries energy near F1 that the uncoupled one lacks
    spec = {c: np.abs(np.fft.rfft(np.diff(u) * np.hanning(len(u) - 1))) for c, u in out.items()}
    f = np.fft.rfftfreq(len(out[True]) - 1, 1 / FS)
    band = (f > 600) & (f < 1000)
    assert spec[True][band].sum() / spec[True].sum() > spec[False][band].sum() / spec[False].sum()


def test_closed_glottis_is_silent_and_rendering_is_finite(resp):
    g = Glottis(0.12, 0.0, 1.4, 0.3, 8000.0, 1.0)
    assert not _render(np.zeros(4000), resp, g)["pressure"].any()
    o = _render(_area(FS // 2, f0=300.0, oq=0.9, gap=0.6, peak=0.3), resp, g)
    assert np.isfinite(o["pressure"]).all() and np.isfinite(o["flow"]).all()


def test_render_follows_targets(shape, resp):
    """Two targets: block weights move the output from one tract's response to the other's."""
    other = it.tract_responses(tube.build_shape(*tube.STORY_VOWELS["i"], 17.5), FS)
    g = Glottis(0.12, 0.0, 1.4, 0.3, 8000.0, 1.0)
    area = _area(FS)
    nb = FS // 16 + 1
    a = it.render(area, [resp, other], np.zeros(nb, int), np.zeros(nb), g)["pressure"]
    b = it.render(area, [resp, other], np.zeros(nb, int), np.ones(nb), g)["pressure"]
    c = it.render(area, [other], np.zeros(nb, int), np.zeros(nb), g)["pressure"]
    assert not np.allclose(a, b) and np.allclose(b, c)


@pytest.mark.parametrize("gap", [0.0, 0.25, 0.43])
def test_area_pulse_source_is_lf_like_with_a_gap(resp, gap):
    """No spectral nulls and an LF-like roll-off at any gap (a smooth sin^2 pulse had both problems), and H1-H2
    rises with the gap."""
    g = Glottis(0.073, 0.0, 1.2, 0.26, 8000.0, 1.0)
    f0, per = 210.0, FS / 210.0

    def h(gap):
        u = _render(_area(FS, f0=f0, oq=0.65, gap=gap, peak=0.073), resp, g, coupled=False)["flow"]
        seg = np.diff(u)[FS // 2:FS // 2 + int(per * 20)]
        X = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        f = np.fft.rfftfreq(len(seg), 1 / FS)
        return np.array([20 * np.log10(X[np.argmin(np.abs(f - k * f0))]) for k in range(1, 11)])
    x = h(gap) - h(gap)[0]
    assert x[1:].min() > -35 and -14 < (x[9] - x[1]) / np.log2(5) < -5
    if gap > 0:
        assert -x[1] > -(h(0.0) - h(0.0)[0])[1] + 1.5


def test_sampler_interactive_clips():
    from voice_analyser_synth.synth.sampler import SynthConfig, generate

    cfg = SynthConfig(p_tube=1.0, p_interactive=1.0, p_subglottal=0.0, duration_s=(1.0, 1.0))
    a, b = generate(3, cfg, 5), generate(3, cfg, 5)
    assert np.array_equal(a.audio, b.audio) and np.isfinite(a.audio).all()
    m = a.meta["tube"]
    assert m["interactive"] and m["glottis"] is not None and "open_df" not in m["targets"][0]
    # at the start (before any transition) the labels are the first target's closed-glottis tube poles,
    # with the tube's own bandwidths
    spk = m["speaker"]
    t0 = m["targets"][0]
    shape = tube.build_shape(t0["q1"], t0["q2"], spk["length_cm"], pharynx_ratio=spk["pharynx_ratio"],
                             area_scale=spk["area_scale"], omega_warp=np.array(spk["omega_warp"]), constrict=t0.get("constrict"),
                             pg=t0["pg_cm"], pm=t0["pm_cm"], perimeter_factor=spk["perimeter_factor"])
    F, B = tube.poles(shape)
    assert np.allclose(a.labels["formants"][0, :3], F[:3], rtol=1e-6)
    assert np.allclose(a.labels["bandwidths"][0, :3], B[:3], rtol=1e-6)
    # D-190: the source label is the clip's harmonic comb (`source_comb`), no longer NaN
    assert np.isfinite(a.labels["source_h_db"]).all() and np.array_equal(a.labels["source_h_db"], a.labels["source_h_db40"][:, :8])
    # the control arm: same draws and labels, no feedback, different audio
    c = generate(3, SynthConfig(p_tube=1.0, p_interactive=1.0, p_subglottal=0.0, duration_s=(1.0, 1.0),
                                interactive_coupled=False), 5)
    assert np.array_equal(c.labels["formants"], a.labels["formants"], equal_nan=True) and not np.allclose(c.audio, a.audio)
    # off by default: no interactive clips and no extra draws
    assert not generate(3, SynthConfig(p_tube=1.0, duration_s=(1.0, 1.0)), 5).meta["tube"]["interactive"]


def test_lf_area_pulse_gives_lf_flow_without_feedback():
    from voice_analyser_synth.synth.coupling import Glottis

    fs, f0 = 16000, 125.0
    g = Glottis(0.12, -0.1, 1.4, 0.3, 8000.0, 1.0)
    shape = tube.build_shape(*tube.STORY_VOWELS[list(tube.STORY_VOWELS)[0]], 17.5)
    resp = it.tract_responses(shape, fs, sub_scale=1.0)
    cyc = np.arange(fs // 2) * f0 / fs
    nb = len(cyc) // 16 + 1
    grid, tab = it.lf_flow_table()
    for rd in (0.6, 1.2, 2.2):
        area = g.peak_area_cm2 * it.lf_area_pulse(cyc, rd, g)
        assert 0.0 <= area.min() and area.max() <= g.peak_area_cm2 + 1e-12
        u = it.render(area, [resp], np.zeros(nb, int), np.zeros(nb), g, coupled=False)["flow"][fs // 4:]
        target = np.interp((np.arange(len(u)) + fs // 4) * f0 / fs % 1.0 * 2048, np.arange(2048), tab[np.argmin(abs(grid - rd))])
        assert np.corrcoef(u, target)[0, 1] > 0.99


def test_lf_area_pulse_solves_the_flow_law_at_every_phase():
    """D-187: the area gives the LF flow through the static law everywhere, the smallest flows included."""
    from voice_analyser_synth.synth.coupling import Glottis
    from voice_analyser_synth.synth.interactive import KT
    from voice_analyser_synth.synth.tube import MU, RHO

    grid, tab = it.lf_flow_table()
    ph = np.arange(20000) / 20000
    for g in (Glottis(0.188, 0.0, 1.47, 0.32, 5800.0, 1.0), Glottis(0.07, 0.0, 1.0, 0.25, 12000.0, 1.0)):
        ka, kv = KT * RHO / 2.0, 12.0 * MU * g.depth_cm * g.length_cm ** 2

        def flow(a):
            a = np.maximum(a, 1e-30)
            qa, qb = ka / a ** 2, kv / a ** 3
            return 2.0 * g.pressure / (qb + np.sqrt(qb * qb + 4.0 * qa * g.pressure))

        for rd in (0.5, 1.08, 2.2):
            gg = np.interp(ph * 2048, np.arange(2049), np.r_[tab[np.argmin(abs(grid - rd))], tab[np.argmin(abs(grid - rd)), 0]])
            a = g.peak_area_cm2 * it.lf_area_pulse(ph, rd, g)
            assert np.max(np.abs(flow(a) - flow(g.peak_area_cm2) * gg)) < 1e-6 * flow(g.peak_area_cm2)


def test_sampler_lf_pulse_option_crosses_pulse_and_feedback():
    from dataclasses import replace

    from voice_analyser_synth.synth.sampler import SynthConfig, generate

    cfg = replace(SynthConfig(), p_interactive=1.0, p_interactive_coupled=0.5, p_lf_pulse=0.5)
    seen = set()
    for i in range(40):
        t = generate(i, cfg, 3).meta["tube"]
        if t and t["interactive"]:
            seen.add((t["pulse"], t["feedback"]))
    assert seen == {("lf", True), ("lf", False), ("rosenberg", True), ("rosenberg", False)}


def test_closure_sharpness():
    cyc = np.linspace(0.0, 3.0, 3000, endpoint=False)
    fr = cyc % 1.0
    te, sq = 0.6, 1.3
    tp = te * sq / (1 + sq)
    tn = te - tp
    rosenberg = np.where(fr < tp, 0.5 * (1 - np.cos(np.pi * fr / tp)), np.where(fr < te, np.cos(np.pi * (fr - tp) / (2 * tn)), 0.0))
    assert np.allclose(it.area_pulse(cyc, te, sq, 0.0, 1.0), rosenberg)
    sharp = it.area_pulse(cyc, te, sq, 0.0, 3.0)
    assert np.all((sharp >= 0) & (sharp <= 1)) and np.allclose(sharp[fr < tp], rosenberg[fr < tp])
    assert np.all(sharp[fr >= te] == 0.0)

    def hf_share(a):  # the area derivative's harmonics 15-60 against 1-5 (3 cycles: harmonic k at bin 3k)
        s = np.abs(np.fft.rfft(np.diff(a))) ** 2
        return s[45:181:3].sum() / s[3:16:3].sum()

    assert hf_share(sharp) > 2.0 * hf_share(rosenberg)


def test_sampler_closure_option():
    from dataclasses import replace

    from voice_analyser_synth.synth.sampler import SynthConfig, generate

    base = replace(SynthConfig(), p_interactive=1.0, p_interactive_coupled=0.5)
    a = generate(4, base, 2)
    assert a.meta["tube"] is None or not a.meta["tube"]["interactive"] or a.meta["tube"]["closure"] == 1.0
    vals = [generate(i, replace(base, interactive_closure=(1.0, 3.0)), 2).meta["tube"] for i in range(12)]
    vals = [t["closure"] for t in vals if t and t["interactive"]]
    assert vals and all(1.0 <= v <= 3.0 for v in vals) and len(set(vals)) == len(vals)


def _harmonics_db(a):  # the area derivative over 3 cycles: harmonic k at bin 3k
    s = np.abs(np.fft.rfft(np.diff(a, append=a[0]))) ** 2
    return 10 * np.log10(s[3::3][:60] + 1e-30)


def test_return_phase():
    from voice_analyser_synth.synth.glottal import open_phase

    cyc = np.linspace(0.0, 3.0, 6000, endpoint=False)
    fr = cyc % 1.0
    for rd in (0.5, 1.0, 1.7, 2.7):
        te, ta = open_phase(rd), float(it.return_fraction(rd))
        ros = it.area_pulse(cyc, te, 1.3, 0.0, 1.0, 0.0)
        ret = it.area_pulse(cyc, te, 1.3, 0.0, 1.0, ta)
        assert np.array_equal(it.area_pulse(cyc, te, 1.3, 0.0, 1.0), ros)  # ret 0 is Rosenberg's pulse
        assert np.all((ret >= 0) & (ret <= 1)) and np.allclose(ret[fr < 0.5 * te], ros[fr < 0.5 * te])
        assert fr[:2000][ret[:2000] > 0].max() > te - 1e-3  # closes later than te, as LF's return phase
        d = np.diff(ret[:2000])
        assert np.max(np.abs(np.diff(d))) < 0.12 * np.max(np.abs(d))  # no slope step (Rosenberg's is 100 %)
        h, hr = _harmonics_db(ret), _harmonics_db(ros)
        tilt = lambda x: x[19:40].mean() - x[0]  # noqa: E731
        assert tilt(h) < tilt(hr) - 5.0  # steeper above the return frequency
        # no nulls: no harmonic more than 8 dB below its neighbours' mean (a sin^2 pulse has ~ -290 dB nulls)
        assert np.min(h[1:-1] - 0.5 * (h[:-2] + h[2:])) > -8.0
    sin2 = np.where(fr < 0.6, np.sin(np.pi * fr / 0.6) ** 2, 0.0)
    hs = _harmonics_db(sin2)
    assert np.min(hs[1:-1] - 0.5 * (hs[:-2] + hs[2:])) < -50.0  # the null check catches what it should


def test_sampler_return_option():
    from dataclasses import replace

    from voice_analyser_synth.synth.sampler import SynthConfig, generate

    base = replace(SynthConfig(), p_interactive=1.0, p_interactive_coupled=0.5)
    off, on = [], []
    for i in range(6):
        a, b = generate(i, base, 2), generate(i, replace(base, interactive_return=True), 2)
        if a.meta["tube"] and a.meta["tube"]["interactive"]:
            assert not a.meta["tube"]["return"] and b.meta["tube"]["return"]
            assert np.array_equal(a.labels["formants"], b.labels["formants"], equal_nan=True)  # no extra draws
            off.append(a.audio)
            on.append(b.audio)
    assert on and any(not np.array_equal(x, y) for x, y in zip(off, on))


def test_z_rolloff_leaves_the_load_below_it_and_zeroes_nyquist():
    """D-191: the window touches the load impedance only from the roll-off up, and its Nyquist value is then near 0
    (not exactly: the response is truncated to N_IR samples after the window, which leaves about 1 % of its size)."""
    from voice_analyser_synth.synth import interactive, tube

    shape = tube.TubeShape(np.full(40, 3.0), np.full(40, 0.4375))
    a = interactive.tract_responses(shape)
    b = interactive.tract_responses(shape, z_rolloff_hz=7000.0)
    fa, fb = np.fft.rfft(a.z, interactive.N_FFT), np.fft.rfft(b.z, interactive.N_FFT)
    f = np.fft.rfftfreq(interactive.N_FFT, 1 / 16000)
    assert np.allclose(a.h, b.h)
    assert abs(np.sum(b.z * (-1.0) ** np.arange(len(b.z)))) < 0.02 * np.abs(a.z).sum()
    lo = f < 6000
    # truncation spreads the window's effect as a near-constant offset: small against the load's own scale
    assert np.max(np.abs(fb[lo] - fa[lo])) < 0.01 * np.max(np.abs(fa[lo]))


def test_oversampled_loop_matches_on_a_stable_clip_and_needs_its_responses():
    """D-192: on a clip that doesn't oscillate, the loop at 32 kHz gives the same sound below 5 kHz within about a dB
    (the 16 kHz loop's discretisation), at the same length; without `os` responses it refuses."""
    from dataclasses import replace

    import pytest

    from voice_analyser_synth.synth import interactive, sampler

    cfg = replace(sampler.SynthConfig(), p_tube=1.0, p_interactive=1.0)
    a = sampler.generate(0, cfg, seed=5059)
    b = sampler.generate(0, replace(cfg, interactive_oversample=2), seed=5059)
    assert a.audio.shape == b.audio.shape and np.isfinite(b.audio).all()
    f = np.fft.rfftfreq(len(a.audio), 1 / 16000)
    lo = (f > 100) & (f < 5000)
    la = 10 * np.log10(np.abs(np.fft.rfft(a.audio))[lo] ** 2 + 1e-20).mean()
    lb = 10 * np.log10(np.abs(np.fft.rfft(b.audio))[lo] ** 2 + 1e-20).mean()
    assert abs(la - lb) < 1.5
    for k in ("formants", "f0", "voiced"):
        assert np.array_equal(a.labels[k], b.labels[k], equal_nan=True)
    shape = interactive.tract_responses.__globals__["TubeShape"](np.full(40, 3.0), np.full(40, 0.4375))
    r = interactive.tract_responses(shape)
    g = sampler.coupling.sample_glottis(np.random.default_rng(0), 15.0)
    with pytest.raises(ValueError):
        interactive.render(np.full(320, 0.1), [r], np.zeros(20, np.int64), np.zeros(20), g, oversample=2)


def test_rolloff_default_removes_an_oscillating_clips_residual():
    """D-193, D-278: a clip that oscillates at Nyquist with the load as it was (truncated, 16 kHz, no roll-off; D-059's
    tube clip 1 at train_v2's config, here rebuilt from the same draws) is flagged by `residual_oscillation`; D-193's
    roll-off removes it, and so does the default since D-278 (the causal load at 32 kHz)."""
    from dataclasses import replace

    from voice_analyser_synth.synth import interactive, sampler

    cfg = replace(sampler.SynthConfig(), p_tube=1.0, p_interactive=1.0, duration_s=(1.5, 1.5),
                  length_cm=(11.0, 11.0), p_length_from_f0=0.0)
    old_cfg = replace(cfg, interactive_load="truncated", interactive_oversample=1, interactive_z_rolloff_hz=None)
    found = None
    for i in range(12):
        old = sampler.generate(i, old_cfg, seed=5059)
        unc = sampler.generate(i, replace(old_cfg, interactive_coupled=False), seed=5059)
        if interactive.residual_oscillation(old.audio, unc.audio) > 0.2:
            found = (i, unc)
            break
    assert found is not None, "no oscillating clip among the first 12 short-tract clips with the old load"
    i, unc = found
    r7 = sampler.generate(i, replace(old_cfg, interactive_z_rolloff_hz=7000.0), seed=5059)
    assert interactive.residual_oscillation(r7.audio, unc.audio) <= 0.01
    new = sampler.generate(i, cfg, seed=5059)
    assert interactive.residual_oscillation(new.audio, unc.audio) <= 0.01


def test_glottal_turbulence_in_the_loop(resp):
    """D-194: CHIMERA's glottal turbulence as a series pressure source in the loop. Off, the render is unchanged; on,
    it adds noise only while the glottis passes enough flow (none with the glottis shut), the noise scales with the
    gain (linear: twice the gain, +6 dB), and most of it is in CHIMERA's band (300-3500 Hz) in the flow."""
    g = Glottis(peak_area_cm2=0.12, gap_offset=0.0, length_cm=1.4, depth_cm=0.3, pressure=8000.0, sub_scale=1.0)
    n = 8000
    area = _area(n, gap=0.1)
    nb = n // 16 + 1
    args = (area, [resp], np.zeros(nb, int), np.zeros(nb), g)
    off = it.render(*args)
    assert np.array_equal(it.render(*args, glottal_noise=None)["flow"], off["flow"])
    d = {k: it.render(*args, glottal_noise=(k * 2e-5, 7))["flow"] - off["flow"] for k in (1, 2)}
    e1, e2 = (np.sum(d[k][2000:] ** 2) for k in (1, 2))
    assert e1 > 0 and abs(10 * np.log10(e2 / e1) - 6.02) < 1.0
    spec = np.abs(np.fft.rfft(d[1][2000:])) ** 2
    f = np.fft.rfftfreq(n - 2000, 1 / FS)
    band, hi = spec[(f > 300) & (f < 3500)].sum(), spec[f >= 5000].sum()  # Re-gated at f0, so it spreads; KL's filters
    assert band > 0.4 * spec.sum() and band > 1.5 * hi
    shut = it.render(np.zeros(n), [resp], np.zeros(nb, int), np.zeros(nb), g, glottal_noise=(2e-5, 7))
    assert not np.any(shut["flow"]) and not np.any(shut["pressure"])


def test_sampler_chimera_turbulence_option():
    """D-194: interactive_chimera_noise_gain replaces the tube's aspiration with CHIMERA's turbulence on CHIMERA-pulse
    clips; the clip's other draws, labels and its pulse stay D-190's."""
    from dataclasses import replace

    from voice_analyser_synth.synth import sampler

    cfg = replace(sampler.SynthConfig(), p_tube=1.0, p_interactive=1.0, p_chimera_pulse=1.0, duration_s=(1.0, 1.0))
    a = sampler.generate(2, cfg, 31, keep_components=True)
    b = sampler.generate(2, replace(cfg, interactive_chimera_noise_gain=2.67e-5), 31, keep_components=True)
    assert not np.any(b.components["aspiration"]) and np.any(a.components["aspiration"])
    assert b.meta["tube"]["chimera"]["noise_gain"] == 2.67e-5
    assert {k: v for k, v in b.meta["tube"]["chimera"].items() if k != "noise_gain"} == a.meta["tube"]["chimera"]
    for k in ("formants", "bandwidths", "f0", "source_h_db40"):
        assert np.array_equal(a.labels[k], b.labels[k], equal_nan=True)
    assert not np.allclose(a.components["voiced"], b.components["voiced"])


def test_sampler_airway_subglottal_option():
    """D-273: the airway load keeps every draw and label of the lumped clip, changes the audio, stays finite at
    oversample 1 and 2, and records itself in the metadata; an unknown mode is refused."""
    from dataclasses import replace

    import pytest

    from voice_analyser_synth.synth import sampler

    cfg = replace(sampler.SynthConfig(), p_tube=1.0, p_interactive=1.0, duration_s=(1.0, 1.0))
    a = sampler.generate(0, cfg, seed=5059)
    b = sampler.generate(0, replace(cfg, interactive_subglottal="airway"), seed=5059)
    assert "subglottal" not in a.meta["tube"] and b.meta["tube"]["subglottal"]["mode"] == "airway"
    assert np.array_equal(a.labels["formants"], b.labels["formants"], equal_nan=True)
    assert np.isfinite(b.audio).all() and not np.allclose(a.audio, b.audio)
    c = sampler.generate(0, replace(cfg, interactive_subglottal="airway", interactive_oversample=2), seed=5059)
    assert np.isfinite(c.audio).all() and c.audio.shape == b.audio.shape
    with pytest.raises(ValueError):
        sampler.generate(0, replace(cfg, interactive_subglottal="branches"), seed=5059)


def test_sampler_piriform_option():
    """D-280: the fossae keep the clip's draws (f0, timing, targets), change the audio and the formant labels, stay
    finite at oversample 2, and record themselves (zeros, branch poles, search counts) in the metadata."""
    from dataclasses import replace

    from voice_analyser_synth.synth import sampler

    cfg = replace(sampler.SynthConfig(), p_tube=1.0, p_interactive=1.0, duration_s=(1.0, 1.0))
    a = sampler.generate(0, cfg, seed=5059)
    b = sampler.generate(0, replace(cfg, interactive_piriform=True), seed=5059)
    assert "piriform" not in a.meta["tube"]
    p = b.meta["tube"]["piriform"]
    assert len(p["zero_hz"]) == 2 and p["n_failed"] == 0 and all(x is not None for x in p["branch_pole_hz"])
    assert np.array_equal(a.labels["f0"], b.labels["f0"], equal_nan=True)
    assert a.meta["tube"]["targets"] == b.meta["tube"]["targets"]
    assert not np.array_equal(a.labels["formants"], b.labels["formants"], equal_nan=True)
    assert np.isfinite(b.audio).all() and not np.allclose(a.audio, b.audio)


@pytest.mark.parametrize("vowel", ["A", "i", "u"])
def test_piriform_branch(vowel):
    """D-280: without fossae every tube result is bit-identical to the plain shape's; with them the transfer has its
    zero near the lower side's quarter-wave zero, the regular and plain matrices give the same load, the continuation
    returns one branch pole per side, and the refinement from those poles finds them again."""
    from dataclasses import replace

    shape = tube.build_shape(*tube.STORY_VOWELS[vowel], 17.5)
    s = 2j * np.pi * np.linspace(50, 7900, 400)
    plain = tube.chain_matrix(s, shape)
    assert all(np.array_equal(x, y) for x, y in zip(plain, tube.chain_matrix(s, shape, regular=True)))
    pir = tube.sample_piriform(np.random.default_rng(1), 17.5)
    br = replace(shape, piriform=pir)
    A, B, C, D = tube.chain_matrix(s, br)
    Ar, Br, Cr, Dr = tube.chain_matrix(s, br, regular=True)
    zr = tube._radiation(s, shape.areas[-1])
    assert np.allclose((A * zr + B) / (C * zr + D), (Ar * zr + Br) / (Cr * zr + Dr), rtol=1e-8)
    f = np.arange(3000.0, 7000.0, 2.0)
    h = np.abs(tube.transfer(f, br))
    fz = pir.zeros_hz().min()
    assert abs(f[np.argmin(h)] / fz - 1) < 0.03
    ft, bt, fb, bb = tube.piriform_poles(br, 7600.0)
    assert len(fb) == 2 and np.all(bt > 0) and np.all(bb > 0)
    r = tube.refine_piriform(br, ft, bt, fb, bb, 7600.0)
    assert np.allclose(r[0], ft) and np.allclose(r[2], fb)
    zl, hl = it.tract_frequency_responses(br, f)
    assert np.all(zl.real >= 0)


@pytest.mark.parametrize("vowel", ["A", "i", "u"])
def test_causal_load_is_passive_and_keeps_the_instantaneous_term(vowel):
    """D-275: the load built from Re Z keeps z[0], is passive on the loop's grid (the truncated one isn't at Nyquist
    for /A/ and /u/), and matches the truncated load below 5 kHz to within a few per cent."""
    shape = tube.build_shape(*tube.STORY_VOWELS[vowel], 17.5)
    a = it.tract_responses(shape, z_rolloff_hz=None)
    b = it.tract_responses(shape, z_rolloff_hz=None, load="causal")
    assert np.isclose(a.z[0], b.z[0]) and np.array_equal(a.h, b.h)
    zb = np.fft.rfft(b.z, it.N_FFT)
    assert zb.real.min() > -0.2
    f = np.fft.rfftfreq(it.N_FFT, 1 / 16000)
    za = np.fft.rfft(a.z, it.N_FFT)
    lo = f < 5000
    assert np.median(np.abs(zb[lo] - za[lo]) / np.abs(za[lo])) < 0.05
    with pytest.raises(ValueError):
        it.tract_responses(shape, load="bilinear")

@pytest.mark.parametrize("vowel", ["A", "i", "u"])
def test_oversampled_responses_from_one_spectrum_match_two_calls(vowel):
    """`tract_responses_oversampled` builds the 16 kHz responses and their `os` from one frequency-response
    computation; the result matches two separate `tract_responses` calls to floating-point precision, for both
    loads, with and without the roll-off, with the lumped load and the airway, at oversample 2 and 4."""
    from voice_analyser_synth.synth import branches

    shape = tube.build_shape(*tube.STORY_VOWELS[vowel], 17.5)
    airway = branches.subglottal(17.5, branches.AIRWAY_DX, np.random.default_rng(0), branches.AIRWAY)
    for m in (2, 4):
        for load in ("truncated", "causal"):
            for ro in (None, 7000.0):
                for sub in (None, airway):
                    kw = dict(sub_scale=1.1, sub_gain=1.3, z_rolloff_hz=ro, sub=sub, load=load)
                    one = it.tract_responses_oversampled(shape, m, FS, **kw)
                    lo = it.tract_responses(shape, FS, **kw)
                    hi = it.tract_responses(shape, FS * m, n_ir=it.N_IR * m, n_fft=it.N_FFT * m, **kw)
                    for a, b in ((one.z, lo.z), (one.h, lo.h), (one.os.z, hi.z), (one.os.h, hi.h)):
                        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError):
        it.tract_responses(shape, FS, spectrum=(np.zeros(10, complex), np.zeros(10, complex)))


def test_area_rate_option_matches_at_the_fs_grid_and_keeps_the_draws():
    """D-285: `glottal_area_track` at rate m gives the fs track's values at every m-th sample (stationary f0), the same
    number of draws (the generator's state after the call), and rate 1 is the default; CHIMERA's `area_track` at rate
    m draws the same; `render` with the area at the loop's rate is finite and as long; at oversample 1 the option
    is a no-op."""
    from voice_analyser_synth.synth import chimera_source, coupling, interactive, voice
    from voice_analyser_synth.synth.chimera_source import CM_H2O, ChimeraSource
    from voice_analyser_synth.synth.kl_set import chimera_body_scale

    c = 61
    e = np.zeros((c, 0))
    traj = voice.Trajectories(np.full(c, 173.0), np.full(c, 1.2), np.ones(c), np.zeros(c), np.zeros(c), e, e, e, e,
                              ra_factor=None, source_coefs=None, source_te=None)
    g = coupling.sample_glottis(np.random.default_rng(3), 15.0)
    for sq in (0.3, None):
        a = interactive.glottal_area_track(traj, g, sq, np.random.default_rng(7))
        b = interactive.glottal_area_track(traj, g, sq, np.random.default_rng(7), rate=2)
        assert len(b["area"]) == 2 * len(a["area"])
        assert np.max(np.abs(b["cycles"][::2] - a["cycles"])) < 1e-9
        assert np.max(np.abs(b["area"][::2] - a["area"])) < 1e-9 * a["area"].max()
        # with jitter the period boundaries fall on the finer grid: the phase moves by a fraction of a sample
        r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
        a = interactive.glottal_area_track(traj, g, sq, r1, jitter=0.01, shimmer_db=0.5)
        b = interactive.glottal_area_track(traj, g, sq, r2, jitter=0.01, shimmer_db=0.5, rate=2)
        assert r1.random() == r2.random()  # same draws
        assert np.max(np.abs(b["cycles"][::2] - a["cycles"])) < 173.0 / 16000.0 / 2
    src = ChimeraSource.from_voice(g.pressure / CM_H2O, breathiness=0.3, tension=0.5, body_scale=chimera_body_scale(15.0)).steady()
    n = (c - 1) * voice.CTRL
    a = chimera_source.area_track(np.full(n, 173.0), g.pressure, src, 16000.0, seed=4)["area"]
    b = chimera_source.area_track(np.full(2 * n, 173.0), g.pressure, src, 16000.0, seed=4, rate=2)["area"]
    assert len(b) == 2 * n and np.isfinite(b).all()
    assert np.corrcoef(a[n // 4:], b[::2][n // 4:])[0, 1] > 0.9  # the same pulse train, not another draw
    shape = interactive.tract_responses.__globals__["TubeShape"](np.full(40, 3.0), np.full(40, 0.4375))
    rr = interactive.tract_responses_oversampled(shape, 2, load="causal")
    area2 = interactive.glottal_area_track(traj, g, 0.3, np.random.default_rng(0), rate=2)["area"]
    out = interactive.render(area2, [rr], np.zeros(c, np.int64), np.zeros(c), g, oversample=2, area_at_loop_rate=True)
    assert len(out["pressure"]) == n and np.isfinite(out["pressure"]).all()


def test_area_rate_loop_keeps_the_clips_draws_and_labels():
    """D-285: interactive_area_rate 'loop' keeps the clip's draws and its f0 and formant labels, changes the audio,
    stays finite; with oversample 1 it is the 'fs' clip exactly."""
    from dataclasses import replace

    from voice_analyser_synth.synth import sampler

    cfg = replace(sampler.SynthConfig(), p_tube=1.0, p_interactive=1.0, duration_s=(1.0, 1.0),
                  interactive_area_rate="fs")  # D-293: 'loop' is the default; compare against 'fs' explicitly
    for i in range(3):
        a = sampler.generate(i, cfg, seed=5059)
        b = sampler.generate(i, replace(cfg, interactive_area_rate="loop"), seed=5059)
        for k in ("formants", "f0", "voiced"):
            assert np.array_equal(a.labels[k], b.labels[k], equal_nan=True)
        assert a.audio.shape == b.audio.shape and np.isfinite(b.audio).all() and not np.allclose(a.audio, b.audio)
    one = replace(cfg, interactive_oversample=1)
    a = sampler.generate(0, one, seed=5059)
    b = sampler.generate(0, replace(one, interactive_area_rate="loop"), seed=5059)
    assert np.array_equal(a.audio, b.audio)


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("with_noise", [False, True])
def test_vectorized_history_matches_scalar_render(coupled, with_noise):
    """Short/startup histories, target changes and turbulence agree with historical tap summation."""
    rng = np.random.default_rng(123)
    n, k, ctrl = 177, 33, 8
    area = rng.uniform(0.0, 0.2, n)
    area[12:48] = 0.0
    z, h = rng.normal(0.0, 0.02, (3, k)), rng.normal(0.0, 0.1, (3, k))
    z[:, 0] = 6.0
    block = rng.integers(0, 3, (n + ctrl - 1) // ctrl)
    w = rng.uniform(0.0, 1.0, len(block))
    noise = rng.uniform(-1.0, 1.0, n) if with_noise else np.zeros(0)
    noise_par = np.array([1e-5, 0.94, 0.5])
    args = (area, np.full(n, 8000.0), z, h, block, w, ctrl, 1.0, 0.3, 1.2,
            it.RHO, it.MU, 32000.0, coupled, noise, noise_par)
    ref = it._render(*args, False)
    got = it._render(*args, True)
    for a, b in zip(got, ref):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-10)
    for x in (area, area.astype(np.float32)[::2]):
        np.testing.assert_allclose(it._convolve_tv(x, h, block, w, ctrl, True),
                                   it._convolve_tv(x, h, block, w, ctrl, False), rtol=1e-12, atol=1e-12)
