"""Nasal murmurs in the waveguide (D-169): oral closures, murmur labels, the measured anchors."""
from dataclasses import replace

import numpy as np
import pytest

from voice_analyser_synth.synth import branches as br
from voice_analyser_synth.synth import kl, kl_set, murmur, tube

DX = kl.section_length()
SPK = tube.TubeSpeaker(tube.STORY_LENGTH_CM, np.ones(tube.N_SECTIONS), 1.0, 1.0, 1.0, 1.0)


def _nostril_response(shape, nas, port_cm, port_cm2, n_ir=1 << 15):
    """|U_nostrils / U_glottis| of the waveguide (rigid glottis, frame held) and the lips' flow."""
    areas, loss, lip, _ = kl._controls([shape], kl.OVERSAMPLE, None, True)
    nj = br.port_junction(port_cm, areas.shape[1], DX)
    fs = kl.FS * kl.OVERSAMPLE
    wall = np.array([tube.WALL_M, tube.WALL_B, tube.WALL_K, 1.0])
    u, _, un = kl._run(areas, *loss, lip, n_ir, np.r_[1.0, np.zeros(n_ir - 1)], 0.0, 0.0, wall, 1 / fs, DX, True, True,
                       *kl._sub_args(None, kl.OVERSAMPLE), *kl._nasal_args(nas, nj, port_cm2, 1, kl.OVERSAMPLE), np.zeros(0), np.zeros(3))
    return np.fft.rfftfreq(n_ir, 1 / fs), np.abs(np.fft.rfft(un)), u


def test_anchors_close_where_measured_and_stay_closed():
    for place, closed in (("m", range(41, 44)), ("n", range(34, 40)), ("ng", range(27, 34))):
        s = murmur.murmur_shape(place, SPK)
        assert set(np.flatnonzero(s.areas == 0.0)) == set(closed)
        warped = replace(SPK, omega_warp=np.exp(0.06 * np.cos(np.pi * np.arange(44) / 44)), area_scale=0.8)
        s2 = murmur.murmur_shape(place, warped, tube.STORY_VOWELS["i"], 0.5, pg=0.3, pm=0.5)
        assert set(np.flatnonzero(s2.areas == 0.0)) == set(closed) and np.all(s2.areas[s2.areas > 0] > 0.01)
        assert s2.length_cm == pytest.approx(tube.STORY_LENGTH_CM + 0.8, abs=1e-9)


@pytest.mark.parametrize("place", ["m", "n", "ng"])
def test_waveguide_matches_the_murmur_model(place):
    """The waveguide's measured poles are `murmur_poles`' (lowest two within 3 %, the rest within 1 %, 150 Hz-4.5 kHz),
    and each predicted zero below 4.5 kHz, and the sinus zero, is a notch of its nostril response within 1 %."""
    s = murmur.murmur_shape(place, SPK)
    nas, pc, port = br.nasal(tube.STORY_LENGTH_CM, DX), br.port_position_cm(s), murmur.STH96_PORT_CM2[place]
    (mu,) = kl.frame_murmurs([s], nasal=nas, port_cm=pc, port_cm2=port)
    (fk, _), = kl.frame_poles([s], nasal=nas, port_cm=pc, port_cm2=port, f_max_hz=5000.0, closable=True)
    ft = mu.F[(mu.F >= 150.0) & (mu.F < 4500.0)]
    fk = fk[fk >= 150.0]
    assert len(fk) >= len(ft)
    err = np.abs(fk[: len(ft)] / ft - 1)
    assert np.all(err[:2] < 0.03) and np.all(err[2:] < 0.01)
    f, H, u = _nostril_response(s, nas, pc, port)
    assert np.abs(u).max() == 0.0  # lips or tongue closed: nothing leaves the mouth
    band = (f > 100.0) & (f < 5000.0)
    fb, hb = f[band], H[band]
    notches = fb[1:-1][(hb[1:-1] < hb[:-2]) & (hb[1:-1] < hb[2:])]
    for z in mu.zeros_F[mu.zeros_F < 4500.0]:
        assert np.min(np.abs(notches / z - 1)) < 0.01, (place, z, notches)
    # the sinus zero is broad (Q 6), so its notch sits where the rest of the response puts it: compare with the
    # continuous model's own notch near it, where it has one (D-169 amendment 1)
    areas = kl._controls([s], kl.OVERSAMPLE, None, True)[0][0]
    oral = tube.TubeShape(areas, np.full(len(areas), DX))
    fc = np.arange(0.9, 1.1, 0.0005) * mu.sinus_F
    hc = np.abs(br.murmur_transfer(fc, oral, br.port_junction(pc, len(areas), DX), port, nas))
    mins = fc[1:-1][(hc[1:-1] < hc[:-2]) & (hc[1:-1] < hc[2:])]
    for zc in mins:
        assert np.min(np.abs(notches / zc - 1)) < 0.01, (place, zc, notches)


def test_closed_mouth_and_velum_radiate_nothing():
    s = murmur.murmur_shape("m", SPK)
    nas = br.nasal(tube.STORY_LENGTH_CM, DX)
    ag = kl.glottal_area(np.full(20, 120.0), 20 * kl.HOP, kl.FS, 0.15)
    out = kl.render([s] * 20, ag, 8000.0, 0.3, 1.2, nasal=nas, port_cm=br.port_position_cm(s), port_cm2=0.0,
                    closable=True)
    assert np.all(out["audio"] == 0.0)
    with pytest.raises(ValueError):
        kl.frame_murmurs([s], nasal=nas, port_cm=br.port_position_cm(s), port_cm2=0.0)


def test_closable_off_keeps_the_floor():
    """Without closable, a zero-area section is floored as before (it leaks: not a closure)."""
    s = murmur.murmur_shape("m", SPK)
    a_off = kl._controls([s], kl.OVERSAMPLE)[0]
    a_on = kl._controls([s], kl.OVERSAMPLE, closable=True)[0]
    assert a_off.min() == pytest.approx(1e-3) and a_on.min() == 0.0
    assert np.array_equal(a_off[a_on > 0], a_on[a_on > 0])


@pytest.mark.slow
def test_murmur_clip_labels():
    cfg = replace(kl_set.KLSetConfig(), p_murmur_target=0.5)
    c = kl_set.generate(2, cfg, seed=5)
    L = c.labels
    cl = L["closure"]
    assert np.isfinite(c.audio).all() and 0 < cl.sum() < len(cl)
    assert np.all(np.isnan(L["formants"][cl])) and np.all(L["formants_mixed"][cl])
    assert np.all(np.sum(np.isfinite(L["murmur_poles"][cl]), 1) >= 3)
    assert np.all(np.isnan(L["murmur_poles"][~cl])) and np.all(L["murmur_zero_partner"][~cl] == -1)
    assert np.all(L["port_cm2"][cl] >= cfg.murmur_port_cm2[0] - 1e-9)
    assert all(len(v) == len(cl) for v in L.values())
    off = kl_set.generate(2, kl_set.KLSetConfig(), seed=5)
    assert set(L) - set(off.labels) == {"closure", "port_cm2", "sinus_zero_hz", "nasal_length_cm", "murmur_poles",
                                         "murmur_bandwidths", "murmur_oral_share", "murmur_zeros",
                                         "murmur_zero_bandwidths", "murmur_zero_partner", "murmur_zero_clear"}
