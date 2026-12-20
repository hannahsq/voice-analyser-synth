"""Interactive glottal source (D-026): glottal flow computed from the glottal area and the acoustic load, so the tract
feeds back into the source (Titze's level-1 interaction: formant ripple in the flow, flow skewing, open-phase F1 and B1
changes), instead of a fixed LF pulse through a filter.

Per sample n, with glottal area A_n (cm^2) and lung pressure P_L (dyn/cm^2), the transglottal pressure drop is
    P_L - p_load,n = k_t rho / (2 A_n^2) U_n |U_n| + R_v,n U_n + (rho d / A_n) dU/dt
(kinetic, viscous and inertive terms of the glottal slit, as `coupling.source_impedance` linearises them; Flanagan 1972,
Ishizaka & Flanagan 1972). The load is the tract's input impedance at the glottis in series with the subglottal system,
as impulse responses: p_load,n = sum_k z_k U_{n-k}. Moving z_0 U_n and the inertance's U_n to the left leaves a
quadratic in U_n, solved in closed form each sample. The lip flow is U_g through the tract's transfer
(U_lips / U_glottis = 1 / (C Z_r + D)); the radiated pressure is its first difference, as the LF derivative is in the
other paths.

The tract is the closed-glottis lossy tube of `tube` (Story's area functions, wall and boundary-layer losses, lip
radiation), so labels stay that tube's poles (`tube.poles`): the same resonances, now heard through a real glottis.
Impulse responses are sampled from the analytic frequency responses (`tract_responses`); a slowly changing tract is
rendered by interpolating the responses of neighbouring articulatory targets per control block.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .coupling import SUBGLOTTAL, Glottis
from .tube import MU, RHO, TubeShape, _chain_matrix_render, _radiation, chain_matrix

KT = 1.0  # transglottal kinetic pressure coefficient (Bernoulli; Titze 2006 uses about 1)
N_IR = 1024  # impulse-response length at 16 kHz (64 ms: B1 >= 25 Hz decays by >= 60 dB)
N_FFT = 2048  # frequency grid for the responses (7.8 Hz; 8192 changes them by ~1e-4 of the peak)


RETURN_DECAYS = 4.0  # area return phase: closure after this many time constants (the corner left: e^-4, 2 %)


def return_fraction(rd: np.ndarray | float) -> np.ndarray:
    """LF's return-phase time constant Ta as a fraction of the period at Rd (Fant 1995: Ra = (4.8 Rd - 1) / 100), as
    `glottal.lf_params` uses it."""
    return np.maximum((4.8 * np.asarray(rd, float) - 1.0) / 100.0, 0.0)


def _return_factor(k):
    """Area left at the hand-over, in units of slope x Ta, for a return phase of k time constants (k -> 0: k / 2)."""
    e = np.exp(-k)
    return 1.0 - k * e / (1.0 - e)


def _return_phase(fr, a, tp, tn, pc, ta):
    """Replace the end of the closing branch with an exponential return to closure (in place on `a`), as LF's return
    phase is built but in area: from t1 the area's slope is -s1 (exp(-(t - t1) / ta) - exp(-k)) / (1 - exp(-k)),
    continuous at t1 and reaching 0 exactly at t2 = t1 + k ta, k = RETURN_DECAYS (fewer if the cycle ends first);
    t1 is where the branch's remaining area is what that slope removes by t2. The slope is continuous everywhere
    (an offset on the area instead left a 2 % slope step at t2, whose interference with t1 rippled the spectrum
    by up to 22 dB at Rd 2.5; LF's flow derivative is smooth there too)."""
    on = ta > 0
    if not np.any(on):
        return a
    fr, tp, tn, pc, ta = fr[on], tp[on], tn[on], pc[on], ta[on]
    half_pi = 0.5 * np.pi

    def branch(u):  # value and -slope (per unit of the period) of the closing branch at normalised time u
        th = half_pi * u ** pc
        return np.cos(th), np.sin(th) * half_pi * pc * u ** (pc - 1.0) / tn

    def excess(u):  # remaining area minus what the tail removes; decreasing in u
        v, s = branch(u)
        k = np.minimum(RETURN_DECAYS, np.maximum(1.0 - (tp + u * tn), 1e-9) / ta)
        return v - s * ta * _return_factor(k)

    lo, hi = np.full(fr.shape, 1e-6), np.ones(fr.shape)
    for _ in range(50):  # bisection: excess > 0 at u -> 0, <= 0 at u = 1
        mid = 0.5 * (lo + hi)
        pos = excess(mid) > 0
        lo, hi = np.where(pos, mid, lo), np.where(pos, hi, mid)
    u1 = 0.5 * (lo + hi)
    t1 = tp + u1 * tn
    _, s1 = branch(u1)
    k = np.minimum(RETURN_DECAYS, np.maximum(1.0 - t1, 1e-9) / ta)
    t2 = t1 + k * ta
    e = np.exp(-k)
    tail = s1 / (1.0 - e) * (ta * (np.exp(-(fr - t1) / ta) - e) - e * (t2 - fr))
    out = a[on]
    out = np.where(fr >= t1, np.where(fr < t2, np.maximum(tail, 0.0), 0.0), out)
    a[on] = out
    return a


def area_pulse(cycles: np.ndarray, te: np.ndarray | float, sq: np.ndarray | float = 1.3,
               gap: np.ndarray | float = 0.0, closure: np.ndarray | float = 1.0,
               ret: np.ndarray | float = 0.0) -> np.ndarray:
    """Glottal area per sample as a fraction of the peak: Rosenberg's (1971) type-C pulse over the open phase
    (opening 0.5 (1 - cos(pi t / Tp)), closing cos(pi (t - Tp) / (2 Tn)), Tp / Tn = sq, Tp + Tn = te in cycles) on top
    of the closed-phase gap. The closing branch ends with a finite slope, a corner at closure as the membranous folds
    meet: the excitation that a smooth (sin^2) pulse lacks. With a sin^2 pulse and a gap the source spectrum had nulls
    and fell 16-18 dB/oct, and every model read F1 25-40 Hz low (D-026); this pulse falls 7-11 dB/oct like the LF
    derivative, and a gap raises H1-H2 as glottal chinks do.

    closure (p >= 1): the closing branch is cos(pi / 2 u^p) over the normalised closing time u, still smooth at the
    peak and closed at the same instant, ending with p times Rosenberg's slope: p = 1 is Rosenberg's pulse, larger p
    a sharper (more pressed) closure with more high-frequency excitation (D-026: Rosenberg's fixed corner leaves the
    source's high-frequency tilt with no range of its own).

    ret (Ta, fraction of the period; 0 = none): a return phase in area space, LF's in the folds' contact rather than
    the flow (D-026). The closing branch hands over, with matching value and slope, to an exponential approach to
    closure with time constant Ta, closed RETURN_DECAYS time constants later (or at the cycle's end): the gradual,
    zipper-like closure of breathy voices. The excitation's spectrum then falls a further 6 dB/oct above about
    1 / (2 pi Ta), as LF's return phase makes it, with no nulls (one real pole, unlike a smooth symmetric pulse such as
    sin^2), and with the feedback on the interaction still shapes the flow from the area. Closure comes later than te.
    `return_fraction` gives Ta from the clip's Rd."""
    fr = np.asarray(cycles) % 1.0
    te = np.broadcast_to(np.asarray(te, float), fr.shape)
    sq = np.broadcast_to(np.asarray(sq, float), fr.shape)
    pc = np.broadcast_to(np.asarray(closure, float), fr.shape)
    tp = te * sq / (1.0 + sq)
    tn = te - tp
    u = np.clip((fr - tp) / tn, 0.0, 1.0)
    a = np.where(fr < tp, 0.5 * (1.0 - np.cos(np.pi * fr / tp)),
                 np.where(fr < te, np.cos(0.5 * np.pi * u ** pc), 0.0))
    ta = np.broadcast_to(np.asarray(ret, float), fr.shape)
    if np.any(ta > 0):
        a = _return_phase(fr, a, tp, tn, pc, ta)
    return gap + (1.0 - gap) * a


_LF_RD = np.round(np.arange(0.3, 2.7001, 0.05), 2)
_LF_N = 2048
_lf_flow_table: np.ndarray | None = None


def lf_flow_table() -> tuple[np.ndarray, np.ndarray]:
    """(Rd grid, flows): one LF period of glottal flow per Rd (the integrated `glottal.lf_waveform`), peak 1, on
    _LF_N phase points."""
    global _lf_flow_table
    if _lf_flow_table is None:
        from .glottal import lf_waveform

        rows = []
        for rd in _LF_RD:
            u = np.cumsum(lf_waveform(float(rd), _LF_N))
            u = np.maximum(u - min(u[0], u[-1]), 0.0)
            rows.append(u / u.max())
        _lf_flow_table = np.array(rows)
    return _LF_RD, _lf_flow_table


_lf_free_tables: dict = {}


def lf_flow_table_free(factors: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """As `lf_flow_table`, with LF's (Ra, Rg, Rk) multiplied by factors at every Rd (D-199; `glottal.lf_offline`). Rd
    grid points where the factors break LF's timing keep the on-line flow (a clip's own Rd values are checked when its
    factors are drawn, `sampler.draw_lf_offline`)."""
    key = tuple(round(float(f), 12) for f in factors)
    if key not in _lf_free_tables:
        from .glottal import _waveform, lf_constants, lf_offline

        grid, base = lf_flow_table()
        rows = []
        for j, rd in enumerate(grid):
            try:
                u = np.cumsum(_waveform(lf_constants(*lf_offline(float(rd), *key)), _LF_N))
                u = np.maximum(u - min(u[0], u[-1]), 0.0)
                rows.append(u / u.max())
            except ValueError:
                rows.append(base[j])
        _lf_free_tables[key] = np.array(rows)
    return _LF_RD, _lf_free_tables[key]


def lf_area_pulse(cycles: np.ndarray, rd: np.ndarray | float, glottis: Glottis,
                  factors: tuple[float, float, float] | None = None, legacy: bool = False) -> np.ndarray:
    """Glottal area per sample, as a fraction of the peak, whose flow without the load's feedback is the LF flow pulse
    at the given Rd (D-026: the LF source in the interactive model, so LF also appears with and without feedback).
    The static flow law of `_render` without the load (Bernoulli plus the viscous term,
    P = KT rho U^2 / (2 A^2) + 12 mu d lg^2 U / A^3) is inverted per sample for A at U = U_peak g(t), with g the LF
    flow (peak 1) and U_peak the flow through the peak area. LF's return phase becomes a gradual closure, longer at
    high Rd; the slope corner at the main excitation is kept.

    For probes, not training sets (D-026): LF describes the flow, whose skew and return phase are partly made by
    the interaction itself (the tract's inertance keeps air moving after the folds close). Inverted through static
    Bernoulli, all of it lands in the area: the glottis is still 27-35 % open at the main excitation, and with the
    load's feedback on top the interaction is counted twice (F3 read 85-113 Hz high, against 8-10 with Rosenberg's
    pulse, which excites at closure).

    factors (D-199): (Ra, Rg, Rk) multipliers off Fant's line (`lf_flow_table_free`); None or all 1: on the line.
    legacy (D-196): the pre-D-187 solve (30 Newton steps from the Bernoulli-only area, unconverged near closure: a flow
    spike at every period boundary), for D-196 stage 2's always-in negatives only."""
    grid, tab = lf_flow_table() if factors is None or all(f == 1.0 for f in factors) else lf_flow_table_free(factors)
    fr = np.asarray(cycles, float) % 1.0
    ri = np.clip(np.round((np.broadcast_to(np.asarray(rd, float), fr.shape) - grid[0]) / 0.05).astype(int), 0, len(grid) - 1)
    x = fr * _LF_N
    i0 = np.floor(x).astype(int) % _LF_N
    w = x - np.floor(x)
    g = (1.0 - w) * tab[ri, i0] + w * tab[ri, (i0 + 1) % _LF_N]
    a_pk, p = glottis.peak_area_cm2, glottis.pressure
    ka = KT * RHO / 2.0
    kv = 12.0 * MU * glottis.depth_cm * glottis.length_cm ** 2

    def flow(area):  # positive root of ka U^2 / A^2 + kv U / A^3 = P
        qa, qb = ka / area ** 2, kv / area ** 3
        return 2.0 * p / (qb + np.sqrt(qb * qb + 4.0 * qa * p))

    u = flow(a_pk) * g
    # P A^3 - ka U^2 A - kv U = 0: Newton from above the root, the Bernoulli-only plus the viscous-only area (D-187:
    # from the Bernoulli-only area, 30 steps didn't converge where the flow is below about 1e-5 of its peak, leaving
    # areas up to 0.17 of the peak instead of 0.002 and a flow spike of up to 12 % of peak at every period boundary);
    # from above, Newton on this increasing, convex cubic converges monotonically
    if legacy:  # D-196: the pre-D-187 start and step count (synth history, before 314f226)
        a, steps = np.maximum(u / np.sqrt(2.0 * p / (KT * RHO)), 1e-12), 30
    else:
        a, steps = np.sqrt(ka / p) * u + np.cbrt(kv * u / p) + 1e-12, 60
    for _ in range(steps):
        f = p * a ** 3 - ka * u ** 2 * a - kv * u
        a = np.maximum(a - f / (3.0 * p * a ** 2 - ka * u ** 2), 1e-12)
    return np.where(g > 0, np.minimum(a / a_pk, 1.0), 0.0)


@dataclass
class TractResponses:
    """Impulse responses of one tract shape at fs: z (N_IR,) load impedance at the glottis, tract plus subglottal
    (cgs acoustic ohm; z[0] includes the instantaneous part), h (N_IR,) U_lips / U_glottis."""

    z: np.ndarray
    h: np.ndarray
    os: "TractResponses | None" = None  # D-192: the same shape's responses at the loop's oversampled rate, if any


def subglottal_impedance(s: np.ndarray, sub_scale: float = 1.0, sub_gain: float = 1.0) -> np.ndarray:
    """Subglottal input impedance: parallel resonances at Ishizaka, Matsudaira & Kaneko's (1976) maxima, as
    `coupling.source_impedance` uses them, scaled in frequency by sub_scale and in magnitude by sub_gain."""
    z = np.zeros_like(s)
    for f, r, b in SUBGLOTTAL:
        w0, bw = 2 * np.pi * f * sub_scale, 2 * np.pi * b * sub_scale
        z = z + sub_gain * r * bw * s / (s * s + bw * s + w0 * w0)
    return z


def tract_frequency_responses(shape: TubeShape, f_hz: np.ndarray, sub_scale: float | None = 1.0,
                              sub_gain: float = 1.0, sub=None, *, compiled: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Load impedance at the glottis (tract input impedance plus subglottal; sub_scale None = no subglottal system)
    and U_lips / U_glottis, at real frequencies f_hz (Hz). sub (D-273): a `branches.Subglottal` airway whose input
    impedance replaces the lumped resonances (sub_scale and sub_gain then unused, the airway carries its own size);
    None (default) keeps the lumped load. compiled uses the Numba matrix kernel for unbranched tracts."""
    f = np.maximum(np.asarray(f_hz, float), 1e-3)
    s = 2j * np.pi * f
    if compiled and shape.piriform is None:
        A, B, C, D = _chain_matrix_render(s, np.asarray(shape.areas, float), np.asarray(shape.lengths, float),
                                          shape.perimeter_factor)
    else:
        A, B, C, D = chain_matrix(s, shape)
    zr = _radiation(s, shape.areas[-1])
    den = C * zr + D
    z = (A * zr + B) / den
    if sub is not None:
        from .branches import subglottal_impedance as airway_impedance

        z = z + airway_impedance(f, sub)
    elif sub_scale is not None:
        z = z + subglottal_impedance(s, sub_scale, sub_gain)
    return z, 1.0 / den


def tract_responses(shape: TubeShape, fs: float = 16000.0, sub_scale: float | None = 1.0, n_ir: int = N_IR,
                    n_fft: int = N_FFT, sub_gain: float = 1.0, z_rolloff_hz: float | None = None, sub=None,
                    load: str = "truncated", spectrum: tuple[np.ndarray, np.ndarray] | None = None) -> TractResponses:
    """Impulse responses from the frequency responses sampled on an n_fft grid up to fs / 2. The tract and
    subglottal responses are causal and decay with their losses, so the periodic inverse transform is the
    (band-limited) impulse response to within its decay over n_fft samples. z_rolloff_hz (D-191): a raised-cosine
    window on the load impedance from this frequency to zero at Nyquist, before the inverse transform (None: none). The
    truncated discrete load can be non-passive at Nyquist (Σ z[k] (-1)^k < 0), which makes the coupled loop in `_render`
    oscillate there; `h` isn't in the loop and is never windowed. sub (D-273): a `branches.Subglottal` airway in place of
    the lumped subglottal load (`tract_frequency_responses`). load (D-275): "truncated" (default, every set before) is
    the inverse transform above; Im Z at Nyquist isn't zero, so the band-limited response has a negative-time part that
    the periodic transform wraps to the buffer's end and n_ir discards, which is what makes the truncated load
    non-passive there. "causal" builds the load from Re Z alone (the even part, folded onto positive time: the discrete
    Hilbert construction), so it is causal with Re Z kept exactly (passive) and the same z[0]. spectrum: (z, h) already
    computed on this call's grid (`tract_frequency_responses` at np.fft.rfftfreq(n_fft, 1 / fs)), used in place of
    computing them (copied, not changed); see `tract_responses_oversampled`."""
    if load not in ("truncated", "causal"):
        raise ValueError(f"load: {load!r} (truncated or causal)")
    f = np.fft.rfftfreq(n_fft, 1.0 / fs)
    if spectrum is None:
        zf, hf = tract_frequency_responses(shape, f, sub_scale, sub_gain, sub)
    else:
        zf, hf = (np.array(x, complex) for x in spectrum)
        if zf.shape != f.shape or hf.shape != f.shape:
            raise ValueError(f"spectrum: {zf.shape} and {hf.shape} points for a grid of {f.shape[0]}")
    # the Nyquist bin of a real sequence must be real: use its real part
    zf[-1], hf[-1] = zf[-1].real, hf[-1].real
    if z_rolloff_hz is not None:
        x = np.clip((f - z_rolloff_hz) / (fs / 2 - z_rolloff_hz), 0.0, 1.0)
        zf = zf * 0.5 * (1.0 + np.cos(np.pi * x))
    if load == "causal":
        e = np.fft.irfft(zf.real, n_fft)
        z = np.zeros(n_fft)
        z[0] = e[0]
        z[1:n_fft // 2] = 2.0 * e[1:n_fft // 2]
        z[n_fft // 2] = e[n_fft // 2]
    else:
        z = np.fft.irfft(zf, n_fft)
    return TractResponses(z[:n_ir].copy(), np.fft.irfft(hf, n_fft)[:n_ir].copy())


def tract_responses_oversampled(shape: TubeShape, oversample: int, fs: float = 16000.0, sub_scale: float | None = 1.0,
                                n_ir: int = N_IR, n_fft: int = N_FFT, sub_gain: float = 1.0,
                                z_rolloff_hz: float | None = None, sub=None, load: str = "truncated") -> TractResponses:
    """`tract_responses` at fs with `os` at oversample x fs (n_ir and n_fft scaled by it: the same duration and
    frequency spacing), from one frequency-response computation: the fs grid is the first n_fft / 2 + 1 points of the
    oversampled one, so its spectrum is that one's first part. Uses the compiled chain matrix for unbranched
    tracts, agreeing with two separate calls to floating-point precision."""
    m = int(oversample)
    f_os = np.fft.rfftfreq(n_fft * m, 1.0 / (fs * m))
    zf, hf = tract_frequency_responses(shape, f_os, sub_scale, sub_gain, sub, compiled=m > 1)
    nb = n_fft // 2 + 1
    kw = dict(sub_scale=sub_scale, sub_gain=sub_gain, z_rolloff_hz=z_rolloff_hz, sub=sub, load=load)
    r = tract_responses(shape, fs, n_ir=n_ir, n_fft=n_fft, spectrum=(zf[:nb], hf[:nb]), **kw)
    r.os = tract_responses(shape, fs * m, n_ir=n_ir * m, n_fft=n_fft * m, spectrum=(zf, hf), **kw)
    return r


@njit(cache=True)
def _dot_history(coeff, flow, i, start, stop):
    """Sum x[i-k] * h[k] for start <= k < stop, with h stored in reverse order.

    Both BLAS inputs are contiguous, and only the available history at the beginning is used.
    """
    return np.dot(coeff[len(coeff) - stop:len(coeff) - start], flow[i - stop + 1:i - start + 1])


@njit(cache=True)
def _render(area, p_lung, z, h, block, w, ctrl, kt, depth, length_g, rho, mu, fs, coupled, noise_w, noise_par,
            vectorized=False):
    """Per-sample flow and lip flow. z, h: (T, K) responses per target; block: target index of each control block's
    start, w: (blocks,) weight of the next target (linear between targets). Returns (U_glottis, U_lips).
    Glottal turbulence (len(noise_w) == n; D-194, `kl._run`'s, CHIMERA's): a pressure source in series between the
    glottis and the tract, noise_par[0] (Re^2 - Re_c^2) / (1 + (Re^2 - Re_c^2) / sat) above Re_c 1800 times the white
    noise noise_w through a first-order high-pass (coefficient noise_par[1]) and a second-order low-pass (noise_par[2]),
    Re from the previous sample's flow and this sample's area, its sign the flow's; it adds to the pressure driving the
    glottis (KL's jump raises the tract side by it, so the tract's load pressure, z * U, is met with it).
    vectorized uses BLAS reductions for the two history sums in oversampled renders. At the original rate,
    sum taps in their historical order for bit-for-bit reproducibility of earlier sets."""
    n = len(area)
    K = z.shape[1]
    ug = np.zeros(n)
    ul = np.zeros(n)
    zc = np.empty(K)
    hc = np.empty(K)
    has_noise = len(noise_w) == n
    nz_hp, nz_l1, nz_l2 = 0.0, 0.0, 0.0
    re_c2 = 1800.0 * 1800.0
    re_sat = 12000.0 * 12000.0 - re_c2
    for i in range(n):
        b = i // ctrl
        if i % ctrl == 0:
            t0 = block[b]
            t1 = min(t0 + 1, z.shape[0] - 1)
            wb = w[b]
            for k in range(K):
                zc[K - 1 - k] = (1.0 - wb) * z[t0, k] + wb * z[t1, k]
                hc[K - 1 - k] = (1.0 - wb) * h[t0, k] + wb * h[t1, k]
        kmax = min(K, i + 1)
        a = area[i]
        hist = 0.0
        if coupled and a > 1e-7:
            if vectorized:
                hist = _dot_history(zc, ug, i, 1, kmax)
            else:
                for k in range(1, kmax):
                    hist += zc[K - 1 - k] * ug[i - k]
        prev = ug[i - 1] if i > 0 else 0.0
        pn = 0.0
        if has_noise:
            wn = noise_w[i]
            nz_hp += (1.0 - noise_par[1]) * (wn - nz_hp)
            nz_l1 += noise_par[2] * ((wn - nz_hp) - nz_l1)
            nz_l2 += noise_par[2] * (nz_l1 - nz_l2)
            if a > 1e-9:
                re = abs(prev) * 2.0 / ((mu / rho) * np.sqrt(np.pi * a))
                if re * re > re_c2:
                    x = re * re - re_c2
                    v = noise_par[0] * x / (1.0 + x / re_sat) * nz_l2
                    pn = v if prev >= 0.0 else -v
        if a > 1e-7:
            inert = rho * depth / a * fs  # inertance times fs (backward difference)
            qa = kt * rho / (2.0 * a * a)
            qb = 12.0 * mu * depth * length_g * length_g / (a * a * a) + inert + (zc[K - 1] if coupled else 0.0)
            c = p_lung[i] + pn - hist + inert * prev
            u = 2.0 * c / (qb + np.sqrt(qb * qb + 4.0 * qa * abs(c)))
        else:
            u = 0.0
        ug[i] = u
        if vectorized:
            ul[i] = _dot_history(hc, ug, i, 0, kmax)
        else:
            s = 0.0
            for k in range(kmax):
                s += hc[K - 1 - k] * ug[i - k]
            ul[i] = s
    return ug, ul


@njit(cache=True)
def _convolve_tv(x, h, block, w, ctrl, vectorized=False):
    """x through the blended responses h (T, K) as in `_render` (no feedback): noise sources at the glottis."""
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    n = len(x)
    K = h.shape[1]
    y = np.zeros(n)
    hc = np.empty(K)
    for i in range(n):
        b = i // ctrl
        if i % ctrl == 0:
            t0 = block[b]
            t1 = min(t0 + 1, h.shape[0] - 1)
            for k in range(K):
                hc[K - 1 - k] = (1.0 - w[b]) * h[t0, k] + w[b] * h[t1, k]
        kmax = min(K, i + 1)
        if vectorized:
            y[i] = _dot_history(hc, x, i, 0, kmax)
        else:
            s = 0.0
            for k in range(kmax):
                s += hc[K - 1 - k] * x[i - k]
            y[i] = s
    return y


def render(area_cm2: np.ndarray, responses: list[TractResponses], block_target: np.ndarray, block_w: np.ndarray,
           glottis: Glottis, ctrl: int = 16, fs: float = 16000.0, coupled: bool = True,
           p_lung: np.ndarray | None = None, oversample: int = 1, glottal_noise: tuple | None = None,
           area_at_loop_rate: bool = False) -> dict[str, np.ndarray]:
    """Glottal flow and radiated pressure for a glottal area waveform (cm^2 per sample) through a tract that moves
    between `responses` (one per articulatory target): control block b uses target block_target[b], blended
    towards the next by block_w[b]. coupled=False drops the load (flow set by the glottis and lung pressure alone),
    the reference for interaction effects. Returns 'flow' (U_g, cm^3/s), 'lip_flow' and 'pressure' (first difference
    of the lip flow, the radiated signal). oversample m > 1 (D-192): the loop runs at m * fs on each response's `os`
    (the same shape at m * fs, `tract_responses` with n_ir and n_fft scaled by m), the area upsampled by m (clipped at
    0), the lung pressure held, control blocks of m * ctrl samples; flow, lip flow and pressure come back at fs through
    `resample_poly` (the pressure, a difference over steps m times shorter, scaled by m). 'flow_os' is the loop's flow
    at m * fs. glottal_noise (D-194): (gain, seed) for CHIMERA's glottal turbulence (`_render`; as `kl.render`'s, the
    gain normalised as CHIMERA's to a 96 kHz reference, the noise drawn at the loop's rate); None (default) for none.
    area_at_loop_rate (D-285): area_cm2 is already at oversample x fs (`glottal_area_track` rate), taken as is
    (clipped at 0) instead of upsampled; the outputs are still at fs."""
    m = int(oversample)
    n = len(area_cm2) // m if area_at_loop_rate else len(area_cm2)
    rs = responses if m == 1 else [r.os for r in responses]
    if m > 1 and any(r is None for r in rs):
        raise ValueError("oversample > 1 needs each response's `os` (tract_responses at the oversampled rate)")
    z = np.stack([r.z for r in rs])
    h = np.stack([r.h for r in rs])
    pl = np.full(n, glottis.pressure) if p_lung is None else np.asarray(p_lung, float)
    a = np.asarray(area_cm2, float)
    if m > 1:
        from scipy.signal import resample_poly

        a = np.maximum(a[: n * m], 0.0) if area_at_loop_rate else np.maximum(resample_poly(a, m, 1)[: n * m], 0.0)
        pl = np.repeat(pl[:n], m)
    fs_in = float(fs) * m
    if glottal_noise is None:
        noise_w, noise_par = np.zeros(0), np.zeros(3)
    else:
        noise_w = np.random.default_rng(int(glottal_noise[1])).uniform(-1.0, 1.0, len(a)) * 1.732
        noise_par = np.array([float(glottal_noise[0]) * np.sqrt(96000.0 / fs_in), np.exp(-2.0 * np.pi * 300.0 / fs_in),
                              1.0 - np.exp(-2.0 * np.pi * 3500.0 / fs_in)])
    ug, ul = _render(a, pl, z, h, np.asarray(block_target, np.int64), np.asarray(block_w, float),
                     ctrl * m, KT, glottis.depth_cm, glottis.length_cm, RHO, MU, fs_in, coupled, noise_w, noise_par, m > 1)
    if m == 1:
        return {"flow": ug, "lip_flow": ul, "pressure": np.diff(ul, prepend=0.0)}
    return {"flow": resample_poly(ug, 1, m)[:n], "lip_flow": resample_poly(ul, 1, m)[:n],
            "pressure": resample_poly(np.diff(ul, prepend=0.0), 1, m)[:n] * m, "flow_os": ug}


def _per_sample_rate(ctrl_values: np.ndarray, rate: int) -> np.ndarray:
    """`voice._per_sample` onto rate x fs (D-285): linear between control points, every rate-th sample the fs one."""
    from .voice import CTRL

    c = len(ctrl_values) - 1
    return np.interp(np.arange(c * CTRL * rate) / (CTRL * rate), np.arange(c + 1), ctrl_values)


def glottal_area_track(traj, glottis: Glottis, sq: float | None, rng: np.random.Generator, jitter: float = 0.0,
                       shimmer_db: float = 0.0, fs: float = 16000.0, closure: float = 1.0, ret: bool = False,
                       lf_factors: tuple[float, float, float] | None = None, lf_legacy: bool = False,
                       rate: int = 1) -> dict:
    """The interactive source's glottal area per sample (`synthesize`; also the KL waveguide's, `kl_set`): the
    Rosenberg pulse at the open quotient of the clip's Rd (LF te), or the LF-derived pulse (sq None), the closed-phase
    gap following it, scaled by the voice envelope; jitter and shimmer per period (drawn here, in that order). Returns
    `area` (cm^2), `pulse` (0-1, for open-phase modulated noise), `va` (the voice envelope per sample), `shimmer`
    (gain per sample) and `cycles`. rate (D-285): every array at rate x fs, the controls interpolated from their
    control points onto that grid (every rate-th sample is the fs one), the phase and pulse evaluated there; the
    jitter and shimmer draws are the same (their count from the fs grid)."""
    from .coupling import gap_from_open_quotient
    from .glottal import open_phase
    from .voice import _glottal_phase, _per_sample

    r = int(rate)
    ps = _per_sample if r == 1 else (lambda x: _per_sample_rate(x, r))
    n_periods = int(np.sum(_per_sample(traj.f0)) / fs * 1.1) + 16
    f0_s = ps(traj.f0)
    jit = np.exp(rng.normal(0.0, jitter, n_periods)) if jitter > 0 else np.ones(n_periods)
    shim = 10 ** (rng.normal(0.0, shimmer_db, n_periods) / 20) if shimmer_db > 0 else np.ones(n_periods)
    cycles, period = _glottal_phase(f0_s, jit, float(fs) * r)
    rd = np.round(traj.rd, 2)
    te_tab = {r: open_phase(float(r)) for r in np.unique(rd)}
    te_s = ps(np.array([te_tab[x] for x in rd]))
    gap = gap_from_open_quotient(te_s, glottis.gap_offset)
    va = ps(traj.voice_amp)
    va_n = va / va.max() if va.max() > 0 else va
    # sq None: the LF-derived pulse at each sample's Rd; otherwise Rosenberg's at speed quotient sq
    if sq is None:
        pulse = lf_area_pulse(cycles, ps(rd), glottis, lf_factors, lf_legacy)  # D-199 factors; D-196 legacy
    else:
        pulse = area_pulse(cycles, te_s, sq, 0.0, closure, return_fraction(ps(rd)) if ret else 0.0)
    area = glottis.peak_area_cm2 * (gap + (1.0 - gap) * pulse) * va_n
    return {"area": area, "pulse": pulse, "va": va, "shimmer": shim[period], "cycles": cycles}


def synthesize(traj, responses: list[TractResponses], block_target: np.ndarray, block_w: np.ndarray, glottis: Glottis,
               sq: float | None, rng: np.random.Generator, jitter: float = 0.0, shimmer_db: float = 0.0,
               hnr_db: float | None = None, extras: dict | None = None, fs: float = 16000.0,
               coupled: bool = True, closure: float = 1.0, ret: bool = False,
               asp_tilt_db_oct: float | None = None, whisper_tilt_db_oct: float | None = None,
               whisper_level: str = "as-is", chimera: dict | None = None, oversample: int = 1,
               glottal_noise: tuple | None = None, lf_factors: tuple[float, float, float] | None = None,
               area_out: dict | None = None, area_rate: str = "fs") -> dict[str, np.ndarray]:
    """The components of `voice.synthesize` with the interactive source (same Trajectories; its poles are ignored:
    the tract is `responses`, blended per control block). The area is the Rosenberg pulse at the open quotient of
    the clip's Rd (LF te), the closed-phase gap following it (`coupling.gap_from_open_quotient`), scaled by the
    voice envelope (onsets and loudness open the glottis less). Aspiration (open-phase modulated) and whisper are
    flow noise at the glottis through the same responses; frication is as in `voice.synthesize`. `extras` (nasal
    and other pole-zero pairs, `tract.sample_extras`) filter every component afterwards. ret: the area return phase
    at each sample's Rd (`area_pulse` ret, `return_fraction`). asp_tilt_db_oct: the aspiration's tilt as
    `voice.synthesize`'s (the noise here is unradiated flow into U_lips / U_glottis, which matches the cascade's radiated
    source); None = the first difference of white noise (every set before D-062). chimera (D-190): {"src":
    `chimera_source.ChimeraSource`, "seed": int}: CHIMERA's area pulse replaces the Rosenberg / LF one (as `kl_set`,
    D-189: its voicing gate on the pressure times the voice envelope, the whole area times the envelope, the jitter and
    shimmer draws made but not applied), and the aspiration's open-phase modulation follows CHIMERA's area before the
    envelope, scaled to 0-1 over the clip. With "noise": (gain, seed) as well (D-194), CHIMERA's glottal turbulence goes
    into the loop (`render` glottal_noise) and replaces the aspiration, as in `kl_set` (D-189); the aspiration's noise
    draw is still made, so the clip's later draws stay. glottal_noise (D-199): (gain, seed) for the turbulence on any pulse,
    replacing the aspiration likewise (chimera["noise"] takes precedence); lf_factors: the LF pulse off Fant's line.
    area_out (D-211): a dict that receives the glottal area track ("area") and its glottal phase ("cycles"), for labels.
    area_rate (D-285): "fs" (default) makes the area at fs and `render` upsamples it to the loop's rate; "loop" makes
    it at oversample x fs (`glottal_area_track` / CHIMERA's `area_track` rate), so the loop gets the pulse's content
    up to its own Nyquist; the labels, the noise's modulation pulse and the shimmer are its every oversample-th
    sample. The draws are the same either way."""
    from scipy.signal import butter, sosfilt

    from . import filters
    from .noise import aspiration_component, whisper_component
    from .voice import CTRL, _per_sample

    if area_rate not in ("fs", "loop"):
        raise ValueError(f"area_rate must be 'fs' or 'loop', not {area_rate!r}")
    r = int(oversample) if area_rate == "loop" else 1
    n = traj.n_samples
    src = glottal_area_track(traj, glottis, sq, rng, jitter, shimmer_db, fs, closure, ret, lf_factors, rate=r)
    if chimera is not None:
        from . import chimera_source

        na = len(src["area"])
        va_n = src["va"] / src["va"].max() if src["va"].max() > 0 else src["va"]
        f0_c = _per_sample(traj.f0) if r == 1 else _per_sample_rate(traj.f0, r)
        raw = chimera_source.area_track(f0_c[:na], glottis.pressure * va_n[:na], chimera["src"], float(fs),
                                        seed=int(chimera["seed"]), rate=r)["area"]
        span = raw.max() - raw.min()
        src = {**src, "area": raw * va_n[:na], "shimmer": np.ones_like(src["shimmer"]),
               "pulse": (raw - raw.min()) / span if span > 0 else np.zeros_like(raw)}
    area_loop = src["area"]  # at r x fs
    if r > 1:  # D-285: everything but the loop's area on the fs grid
        src = {k: np.asarray(v)[::r] for k, v in src.items()}
    area, pulse, va, cycles = src["area"], src["pulse"], src["va"], src["cycles"]
    if area_out is not None:  # D-211: the rendered glottal area (cm^2, per sample), for labels; nothing else changes
        area_out["area"] = np.asarray(area)
        area_out["cycles"] = np.asarray(cycles)  # its glottal phase (the sampler's area labels)
    bt, bw = np.asarray(block_target, np.int64), np.asarray(block_w, float)
    turb = (chimera or {}).get("noise") or glottal_noise
    out = {"voiced": render(area_loop if r > 1 else area, responses, bt, bw, glottis, CTRL, fs, coupled,
                            oversample=oversample, glottal_noise=turb, area_at_loop_rate=r > 1)["pressure"]
           * src["shimmer"], "cycles": cycles}  # D-192: the loop at oversample x fs; noise stays at fs
    h = np.stack([r.h for r in responses])
    if hnr_db is not None and turb is not None:  # D-194: the turbulence (in "voiced") replaces the aspiration
        rng.standard_normal(n + 1)
        out["aspiration"] = np.zeros(n)
    elif hnr_db is not None:
        white = rng.standard_normal(n + 1)
        out["aspiration"] = aspiration_component(
            white, 0.25 + 0.75 * pulse, va, out["voiced"], tilt_db_oct=asp_tilt_db_oct,
            tract=lambda x: _convolve_tv(x, h, bt, bw, CTRL, oversample > 1), hnr_db=hnr_db, fs=fs)
    wa = _per_sample(traj.whisper_amp)
    if wa.any():
        white = rng.standard_normal(n + 1)
        out["whisper"] = whisper_component(
            white, wa, tilt_db_oct=whisper_tilt_db_oct, tract=lambda x: _convolve_tv(x, h, bt, bw, CTRL, oversample > 1), fs=fs,
            level=whisper_level)
    fa = _per_sample(traj.fric_amp)
    if fa.any():
        sos = butter(4, rng.uniform(2000, 5000), "highpass", fs=fs, output="sos")
        out["frication"] = sosfilt(sos, rng.standard_normal(n)) * fa * 0.05
    if extras is not None and len(extras["extra_pole_f"]) + len(extras["extra_zero_f"]) > 0:
        f = np.r_[extras["extra_pole_f"], extras["extra_zero_f"]]
        b = np.r_[extras["extra_pole_b"], extras["extra_zero_b"]]
        is_zero = np.r_[np.zeros(len(extras["extra_pole_f"]), bool), np.ones(len(extras["extra_zero_f"]), bool)]
        for k in [k for k in out if k != "cycles"]:
            out[k] = filters.filter_tv(out[k], np.repeat(f[:, None], n, 1), np.repeat(b[:, None], n, 1), fs, is_zero)
    out["total"] = sum(v for k, v in out.items() if k != "cycles")
    return out


def residual_oscillation(coupled: np.ndarray, uncoupled: np.ndarray, win: int = 160, flip: float = 0.8,
                         quiet: float = 0.05) -> float:
    """D-193's matched Nyquist windows: the share of windows (win samples), loud (at least `quiet` of their render's
    RMS) in either render, that are Nyquist-dominated (the signal changes sign on more than `flip` of their samples) in
    the coupled render and not in the same clip's uncoupled render (`interactive_coupled` False: the same noise and
    labels, no loop). The interactive loop's residual oscillation at Nyquist; clips above 0.01 are D-193's flagged
    ones. Needs the uncoupled render, so set generation doesn't run it."""
    def windows(x):
        x = np.asarray(x, float)
        rms = np.sqrt(np.mean(x ** 2)) + 1e-20
        n = (len(x) - 1) // win
        seg = x[: n * win].reshape(n, win)
        return (np.mean(np.abs(np.diff(np.sign(seg), axis=1)) > 0, axis=1) > flip,
                np.sqrt(np.mean(seg ** 2, axis=1)) >= quiet * rms)

    fc, lc = windows(coupled)
    fu, lu = windows(uncoupled)
    n = min(len(fc), len(fu))
    m = lc[:n] | lu[:n]
    return float(np.mean((fc[:n] & ~fu[:n])[m])) if m.any() else 0.0


def blend_shapes(a: TubeShape, b: TubeShape, w: float) -> TubeShape:
    """Area function between two articulations: diameters and tubelet lengths linear in w (Story's model is linear in
    diameter), perimeter factor and piriform fossae (D-280) from a (the same speaker)."""
    d = (1.0 - w) * np.sqrt(a.areas) + w * np.sqrt(b.areas)
    return TubeShape(d * d, (1.0 - w) * a.lengths + w * b.lengths, a.perimeter_factor, a.piriform)
