"""Signal synthesis from control-rate trajectories (plan §5.1).

Voiced component: additive synthesis. Harmonic k at control point c has complex amplitude
c_k(Rd_c) * H_c(k f0_c), where c_k is the LF source spectrum and H_c the tract cascade
response, so the output is band-limited at any f0 and its harmonic amplitudes equal
source x |H(k f0)| exactly on stationary, unperturbed settings. Jitter and shimmer are
applied per glottal period.

With glottal coupling (D-023, `synthesize(..., coupling=...)`), the voiced component is instead the same
band-limited LF source rendered in the time domain and filtered by `filters.filter_tv`, with every coupled pole's
frequency and bandwidth moving within each cycle towards its open-glottis value as the glottis opens (the harmonic
path can't vary the tract within a period). Labels stay the closed-glottis poles.

Noise components go through the same cascade in the time domain (`filters.filter_tv`):
aspiration (modulated by glottal opening, level set by HNR), whisper (unmodulated, through
the tract) and frication (high-passed, not through the tract). Noise sources are flow, so
they get the radiation first difference; the LF derivative already includes it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.signal import butter, sosfilt

from . import filters
from .glottal import source_coefficients

# the noise sources live in `noise.py` (D-064); imported here because this module's noise components
# and every caller used to read them from `voice`
from .noise import (ASPIRATION_FLAT_BELOW_HZ, WHISPER_FLAT_BELOW_HZ, aspiration_component, band_energy,  # noqa: F401
                    level_gain, noise_source, tilted_noise, whisper_component, whisper_noise)

FS = 16000
CTRL = 16  # samples per control point (1 ms)
NYQ_TAPER_HZ = (7400.0, 7800.0)  # harmonics fade out across this band


@dataclass
class Trajectories:
    """Control-rate trajectories, C points at CTRL-sample spacing (point c at sample c * CTRL)."""

    f0: np.ndarray  # (C,) Hz, defined everywhere (used for phase even when unvoiced)
    rd: np.ndarray  # (C,)
    voice_amp: np.ndarray  # (C,) linear amplitude of the voiced source (0 = unvoiced)
    whisper_amp: np.ndarray  # (C,) unmodulated noise through the tract
    fric_amp: np.ndarray  # (C,) high-passed noise, not through the tract
    poles_f: np.ndarray  # (C, P) all poles (oral first), NaN = absent
    poles_b: np.ndarray
    zeros_f: np.ndarray  # (C, Z)
    zeros_b: np.ndarray
    ra_factor: float | None = None  # D-160: LF's return phase off Fant's line by this factor (None: on it)
    # D-195: another source's harmonic coefficients per control point (C, K) complex, re Ee = 1 as LF's, and its open
    # quotient (C,) for the aspiration's open phase; None (default): LF's at the trajectory's Rd
    source_coefs: np.ndarray | None = None
    source_te: np.ndarray | None = None

    @property
    def n_samples(self) -> int:
        return (len(self.f0) - 1) * CTRL


@njit(cache=True)
def _glottal_phase(f0, jitter, fs):
    """Phase in cycles per sample and period index; period m runs at f0 * jitter[m]."""
    n = len(f0)
    ph = np.empty(n)
    idx = np.empty(n, np.int64)
    acc = 0.0
    m = 0
    for i in range(n):
        ph[i] = acc
        idx[i] = m
        acc += f0[i] * jitter[min(m, len(jitter) - 1)] / fs
        while acc >= m + 1:
            m += 1
    return ph, idx


@njit(cache=True)
def _additive(cycles, mag, phs, kmax, ctrl):
    n = len(cycles)
    y = np.zeros(n)
    two_pi = 2.0 * np.pi
    for i in range(n):
        c0 = i // ctrl
        w = (i - c0 * ctrl) / ctrl
        c1 = c0 + 1
        kk = max(kmax[c0], kmax[c1])
        base = two_pi * cycles[i]
        s = 0.0
        for k in range(kk):
            m = (1.0 - w) * mag[c0, k] + w * mag[c1, k]
            if m != 0.0:
                s += m * np.cos((k + 1) * base + (1.0 - w) * phs[c0, k] + w * phs[c1, k])
        y[i] = s
    return y


def _coefs(traj: Trajectories, k_max: int) -> np.ndarray:
    """The LF source's harmonics at the trajectory's Rd; off Fant's line in Ra when traj.ra_factor is set (D-160).
    The call without the factor is the original one, so scripts that substitute `source_coefficients` still work.
    D-195: `traj.source_coefs` when set (zero above its last harmonic)."""
    if traj.source_coefs is not None:
        c = traj.source_coefs[:, :k_max]
        return c if c.shape[1] == k_max else np.pad(c, ((0, 0), (0, k_max - c.shape[1])))
    if traj.ra_factor is None:
        return source_coefficients(traj.rd, k_max)
    return source_coefficients(traj.rd, k_max, ra_factor=traj.ra_factor)


def harmonic_amplitudes(traj: Trajectories, k_max: int, fs: float = FS) -> np.ndarray:
    """Complex amplitude of harmonics 1..k_max at each control point: c_k(Rd) H(k f0) * taper."""
    k = np.arange(1, k_max + 1)
    fk = traj.f0[:, None] * k[None, :]
    h = filters.response(fk, traj.poles_f[:, None, :], traj.poles_b[:, None, :], fs,
                         traj.zeros_f[:, None, :], traj.zeros_b[:, None, :])
    taper = np.clip((NYQ_TAPER_HZ[1] - fk) / (NYQ_TAPER_HZ[1] - NYQ_TAPER_HZ[0]), 0.0, 1.0)
    return _coefs(traj, k_max) * h * taper


def _per_sample(ctrl_values: np.ndarray) -> np.ndarray:
    """Linear interpolation from control points to samples (last control point excluded)."""
    c = len(ctrl_values) - 1
    pos = np.arange(c * CTRL) / CTRL
    return np.interp(pos, np.arange(c + 1), ctrl_values)


def _sections_per_sample(freqs: np.ndarray, bws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(S, N) per-sample section frequencies/bandwidths; sections absent at either end stay absent."""
    if freqs.shape[1] == 0:
        return np.zeros((0, (len(freqs) - 1) * CTRL)), np.zeros((0, (len(freqs) - 1) * CTRL))
    f = np.stack([_per_sample(np.nan_to_num(freqs[:, s], nan=-1.0)) for s in range(freqs.shape[1])])
    b = np.stack([_per_sample(np.nan_to_num(bws[:, s], nan=1.0)) for s in range(freqs.shape[1])])
    absent = np.stack([_per_sample(np.isnan(freqs[:, s]).astype(float)) for s in range(freqs.shape[1])]) > 0
    f[absent] = np.nan
    return f, b


def tract_filter(x: np.ndarray, traj: Trajectories, fs: float = FS) -> np.ndarray:
    pf, pb = _sections_per_sample(traj.poles_f, traj.poles_b)
    zf, zb = _sections_per_sample(traj.zeros_f, traj.zeros_b)
    freqs = np.concatenate([pf, zf])
    bws = np.concatenate([pb, zb])
    is_zero = np.r_[np.zeros(len(pf), bool), np.ones(len(zf), bool)]
    return filters.filter_tv(x, freqs, bws, fs, is_zero)


def glottal_opening(cycles: np.ndarray, te_s: np.ndarray, gap: float | np.ndarray = 0.0) -> np.ndarray:
    """Opening per sample as a fraction of the peak: sin^2 over the open phase (as the aspiration modulation), and
    the residual gap (scalar or per sample) during the closed phase."""
    frac = cycles % 1.0
    return gap + (1.0 - gap) * np.where(frac < te_s, np.sin(np.pi * frac / te_s) ** 2, 0.0)


def _open_phase_te(traj: Trajectories) -> np.ndarray:
    from .glottal import open_phase

    if traj.source_te is not None:  # D-195
        return _per_sample(traj.source_te)
    return _per_sample(np.array([open_phase(r) for r in np.round(traj.rd, 2)]))


def fitted_shape_power(f_hz: np.ndarray, hp_hz: float, lp_hz: float, tilt_db_oct: float) -> np.ndarray:
    """D-198's noise shape (power): second-order Butterworth high-pass and low-pass magnitudes (the low-pass may lie above
    Nyquist: the fitted curve, not a realisable filter) times (f / 1 kHz)^tilt in dB per octave; 0 at DC."""
    f = np.maximum(np.asarray(f_hz, float), 1e-9)
    r_hp, r_lp = (f / hp_hz) ** 4, (f / lp_hz) ** 4
    p = r_hp / (1 + r_hp) / (1 + r_lp) * (f / 1000.0) ** (tilt_db_oct / (10 * np.log10(2)))
    return np.where(np.asarray(f_hz) > 0, p, 0.0)


def _fitted_aspiration(traj: Trajectories, cycles: np.ndarray, va: np.ndarray, voiced: np.ndarray, white: np.ndarray,
                       fit: dict, asp_tract, fs: float) -> np.ndarray:
    """D-198: white noise shaped in the frequency domain by `fitted_shape_power`; its amplitude follows the cascade's own
    LF flow pulse (peak 1) at each sample's Rd as floor + (1 - floor) g^k (the turbulence follows the flow); times the
    voice envelope; through the aspiration's tract; scaled so its level against the voiced component (1-5 kHz, over the
    loud samples, as `aspiration_component`'s) is a + b log2(f0 / 200) + c log2(length / 17.5) + e dB, f0 the clip's
    median over its loud control points. D-200: with `timing_slopes`, floor and k (and with `level_slopes`, the level)
    gain linear terms in the clip's Rd - 1.5 and log2 of its Ra factor (`fit["ra_factor"]`, None on the line).
    D-196: `g_period` (one period of the source's own flow, peak 1) replaces the LF flow for the timing, and `x` (the
    source's terms) replaces (Rd - 1.5, log2 Ra factor); the slopes then run floor's over x, k's over x."""
    from scipy.signal import butter, sosfilt

    from .interactive import _LF_N, lf_flow_table

    n = len(cycles)
    x = np.fft.rfft(white[:n])
    h = np.sqrt(fitted_shape_power(np.fft.rfftfreq(n, 1.0 / fs), fit["hp_hz"], fit["lp_hz"], fit["tilt_db_oct"]))
    noise = np.fft.irfft(x * h, n)
    if fit.get("g_period") is not None:  # D-196: the source's own flow period
        gp = np.asarray(fit["g_period"], float)
        ph = (cycles % 1.0) * len(gp)
        i0 = np.floor(ph).astype(int) % len(gp)
        w = ph - np.floor(ph)
        g = np.clip((1.0 - w) * gp[i0] + w * gp[(i0 + 1) % len(gp)], 0.0, 1.0)
    else:
        grid, tab = lf_flow_table()
        rd = np.clip(np.round((_per_sample(traj.rd)[:n] - grid[0]) / 0.05).astype(int), 0, len(grid) - 1)
        ph = (cycles % 1.0) * _LF_N
        i0 = np.floor(ph).astype(int) % _LF_N
        w = ph - np.floor(ph)
        g = np.clip((1.0 - w) * tab[rd, i0] + w * tab[rd, (i0 + 1) % _LF_N], 0.0, 1.0)
    va_c = traj.voice_amp
    loud = va_c > 0.5 * va_c.max()
    floor, kk, extra_db = fit["floor"], fit["k"], 0.0
    if "timing_slopes" in fit and fit.get("x") is not None:  # D-196: the source's own terms
        xv = np.asarray(fit["x"], float)
        m = len(xv)
        ts = np.asarray(fit["timing_slopes"], float)
        floor = float(np.clip(floor + ts[:m] @ xv, 0.0, 0.99))
        kk = float(max(kk + ts[m:] @ xv, 0.1))
        extra_db = float(np.asarray(fit["level_slopes"], float) @ xv)
    elif "timing_slopes" in fit:  # D-200: linear in the clip's Rd - 1.5 and log2 of its Ra factor
        x_rd = float(np.median(traj.rd[loud] if loud.any() else traj.rd)) - 1.5
        x_ra = float(np.log2(fit["ra_factor"])) if fit.get("ra_factor") else 0.0
        fs_, ks_ = fit["timing_slopes"][:2], fit["timing_slopes"][2:]
        floor = float(np.clip(floor + fs_[0] * x_rd + fs_[1] * x_ra, 0.0, 0.99))
        kk = float(max(kk + ks_[0] * x_rd + ks_[1] * x_ra, 0.1))
        extra_db = fit["level_slopes"][0] * x_rd + fit["level_slopes"][1] * x_ra
    mod = floor + (1.0 - floor) * g ** kk
    vv = va[:n]
    asp = asp_tract(noise * mod * vv)
    on = vv > 0.5 * vv.max() if vv.max() > 0 else np.zeros(n, bool)
    if not on.any():
        return asp
    sos = butter(4, [1000, 5000], "band", fs=fs, output="sos")
    ea, ev = np.sum(sosfilt(sos, asp)[on] ** 2), np.sum(sosfilt(sos, voiced[:n])[on] ** 2)
    if ea <= 0 or ev <= 0:
        return asp
    f0m = float(np.median(traj.f0[loud])) if loud.any() else float(np.median(traj.f0))
    target = fit["a"] + fit["b"] * np.log2(f0m / 200.0) + fit["c"] * np.log2(fit["length_cm"] / 17.5) + fit["e"] + extra_db
    return asp * 10 ** ((target - 10 * np.log10(ea / ev)) / 20)


def _chimera_shape(ph: np.ndarray, oq: float, skew: float, sharp: float) -> np.ndarray:
    """`chimera_source._shape` over an array of phases."""
    t = ph / oq
    s = min(max(skew, 0.3), 0.9)
    u = (t - s) / (1.0 - s)
    soft, hard = 0.5 + 0.5 * np.cos(np.pi * u), np.cos(0.5 * np.pi * u)
    out = np.where(t < s, 0.5 - 0.5 * np.cos(np.pi * t / s), soft + (hard - soft) * sharp)
    return np.where(ph >= oq, 0.0, out)


def _turbulence_flow(traj: Trajectories, cycles: np.ndarray, va: np.ndarray, turb: dict, fs: float) -> np.ndarray:
    """D-197: the turbulence (`turbulence.pressure_noise`) from a glottal area on the clip's glottal phase."""
    from .coupling import gap_from_open_quotient
    from .interactive import lf_area_pulse
    from .source_comb import flow_from_area
    from .turbulence import pressure_noise

    g = turb["glottis"]
    n = len(cycles)
    va_n = (va / va.max() if va.max() > 0 else va)[:n]
    src = turb.get("chimera")
    if src is not None:
        oq = min(max(src.open_quotient - 0.18 * (src.effort - 0.5), 0.25), 0.98)
        area = (src.amplitude * (0.45 + 0.75 * src.effort) * _chimera_shape(cycles % 1.0, oq, src.skew, src.closure_sharpness)
                + src.abduction + src.chink)
    else:
        gap = gap_from_open_quotient(_open_phase_te(traj)[:n], g.gap_offset)
        area = g.peak_area_cm2 * (gap + (1.0 - gap) * lf_area_pulse(cycles, _per_sample(traj.rd)[:n], g))
    area = area * va_n
    flow = flow_from_area(area, g.pressure, g.depth_cm, g.length_cm)
    return pressure_noise(area, flow, float(turb["gain"]), int(turb["seed"]), fs)


def _voiced_coupled(traj: Trajectories, cycles: np.ndarray, coupling: dict, k_max: int, fs: float) -> np.ndarray:
    """The LF source alone (band-limited, as the harmonic path) through the tract in the time domain, poles moving
    with the glottal opening: F(t) = F (1 + df a(t)), B(t) = B (1 + (bm - 1) a(t)). coupling: "df", "bm" (C, P) at
    control points, P = the oral poles they cover (extra poles and zeros don't move); the closed-phase opening as a
    fraction of the peak: "gap_offset" (follows the open quotient, `coupling.gap_from_open_quotient`) or a fixed
    "gap" (default 0)."""
    k = np.arange(1, k_max + 1)
    fk = traj.f0[:, None] * k[None, :]
    taper = np.clip((NYQ_TAPER_HZ[1] - fk) / (NYQ_TAPER_HZ[1] - NYQ_TAPER_HZ[0]), 0.0, 1.0)
    amp = _coefs(traj, k_max) * taper
    kmax = np.minimum(np.ceil(NYQ_TAPER_HZ[1] / traj.f0).astype(np.int64), k_max)
    src = _additive(cycles, np.abs(amp) * traj.voice_amp[:, None], np.unwrap(np.angle(amp), axis=0), kmax, CTRL)
    f, b, z = _coupled_tract(traj, cycles, coupling)
    return filters.filter_tv(src, f, b, fs, z)


def _coupled_tract(traj: Trajectories, cycles: np.ndarray, coupling: dict) -> tuple:
    """The coupled tract per sample (`_voiced_coupled`): (freqs, bandwidths, is_zero) for `filters.filter_tv`."""
    te_s = _open_phase_te(traj)
    if "gap_offset" in coupling:
        from .coupling import gap_from_open_quotient

        gap = gap_from_open_quotient(te_s, coupling["gap_offset"])
    else:
        gap = coupling.get("gap", 0.0)
    a = glottal_opening(cycles, te_s, gap)
    pf, pb = _sections_per_sample(traj.poles_f, traj.poles_b)
    n_c = coupling["df"].shape[1]
    df = np.stack([_per_sample(coupling["df"][:, j]) for j in range(n_c)])
    bm = np.stack([_per_sample(coupling["bm"][:, j]) for j in range(n_c)])
    pf[:n_c] = pf[:n_c] * (1.0 + df * a)
    pb[:n_c] = pb[:n_c] * (1.0 + (bm - 1.0) * a)
    zf, zb = _sections_per_sample(traj.zeros_f, traj.zeros_b)
    is_zero = np.r_[np.zeros(len(pf), bool), np.ones(len(zf), bool)]
    return np.concatenate([pf, zf]), np.concatenate([pb, zb]), is_zero


# whisper and /h/ noise is not rescaled to a level by the caller (aspiration is, by HNR): with a 50 Hz floor, -12 dB/oct
# gave +52 dB at 50 Hz re 1 kHz and an /h/ louder than the vowel (D-064). So its tilt stops below 500 Hz and the noise
# keeps the power of the first difference of unit white noise (variance 2), the default it replaces: only the shape changes
# (WHISPER_FLAT_BELOW_HZ and both sources are in `noise.py`; D-064 moved them there from here)


def synthesize(traj: Trajectories, rng: np.random.Generator, jitter: float = 0.0, shimmer_db: float = 0.0,
               hnr_db: float | None = None, fs: float = FS, coupling: dict | None = None,
               asp_tilt_db_oct: float | None = None, whisper_tilt_db_oct: float | None = None,
               whisper_level: str = "as-is", coupled_aspiration: bool = False,
               turbulence: dict | None = None, fitted_aspiration: dict | None = None) -> dict[str, np.ndarray]:
    """Render the components. Returns dict of float64 arrays (same length) and 'cycles' (glottal phase).

    jitter: SD of the per-period relative period perturbation; shimmer_db: SD of per-period amplitude (dB).
    hnr_db: voiced-to-aspiration energy ratio over voiced samples; None = no aspiration.
    coupling: glottal coupling within the cycle (`_voiced_coupled`); None = the harmonic path.
    asp_tilt_db_oct: the aspiration noise's spectral tilt before the tract (dB per octave, 0 = white, re 1 kHz, flat
    below 50 Hz); None = the first difference of white noise (about +6 dB/octave, every set before D-048). The same
    random draws either way, so a clip differs only in its aspiration.
    coupled_aspiration: with coupling, aspiration goes through the coupled tract (poles moving with the opening, as the
    voiced source) instead of the closed-glottis one, which leaks the closed F1 into the audio (D-081). Off by default
    (every set before D-085); the same random draws either way.
    turbulence (D-197): {"gain", "seed", "glottis", "chimera" (a `ChimeraSource` or None)}: the aspiration is CHIMERA's
    glottal turbulence (`turbulence.pressure_noise`) instead, from a glottal area built on this clip's own glottal phase
    (the LF-derived area at each sample's Rd with the closed-phase gap from the open quotient, or CHIMERA's steady pulse)
    times the voice envelope and the static flow it passes at the glottis's pressure; first-differenced and through the
    aspiration's tract. The aspiration's noise draw is still made, so later draws stay; hnr_db is not used.
    fitted_aspiration (D-198): {"hp_hz", "lp_hz", "tilt_db_oct", "floor", "k", "a", "b", "c", "e", "length_cm"}: the
    aspiration fitted to the turbulence in KL and the tube (`_fitted_aspiration`) instead of the classic one; the same
    noise draw; hnr_db is not used.
    """
    n = traj.n_samples
    f0_s = _per_sample(traj.f0)
    n_periods = int(np.sum(f0_s) / fs * 1.1) + 16
    jit = np.exp(rng.normal(0.0, jitter, n_periods)) if jitter > 0 else np.ones(n_periods)
    shim = 10 ** (rng.normal(0.0, shimmer_db, n_periods) / 20) if shimmer_db > 0 else np.ones(n_periods)
    cycles, period = _glottal_phase(f0_s, jit, float(fs))

    k_max = int(min(256, np.ceil(NYQ_TAPER_HZ[1] / max(traj.f0.min(), 1.0))))
    if coupling is not None:
        voiced = _voiced_coupled(traj, cycles, coupling, k_max, fs) * shim[period]
    else:
        amp = harmonic_amplitudes(traj, k_max, fs)
        kmax = np.minimum(np.ceil(NYQ_TAPER_HZ[1] / traj.f0).astype(np.int64), k_max)
        mag = np.abs(amp) * traj.voice_amp[:, None]
        phs = np.unwrap(np.angle(amp), axis=0)
        voiced = _additive(cycles, mag, phs, kmax, CTRL) * shim[period]

    out = {"voiced": voiced, "cycles": cycles}
    va = _per_sample(traj.voice_amp)
    if hnr_db is not None:
        from .glottal import open_phase

        te = traj.source_te if traj.source_te is not None else np.array([open_phase(r) for r in np.round(traj.rd, 2)])
        frac = cycles % 1.0
        te_s = _per_sample(te)
        mod = np.where(frac < te_s, 0.25 + 0.75 * np.sin(np.pi * frac / te_s) ** 2, 0.25)
        white = rng.standard_normal(n + 1)
        if coupled_aspiration and coupling is not None:
            ct = _coupled_tract(traj, cycles, coupling)
            asp_tract = lambda x: filters.filter_tv(x, ct[0], ct[1], fs, ct[2])  # noqa: E731
        else:
            asp_tract = lambda x: tract_filter(x, traj, fs)  # noqa: E731
        if fitted_aspiration is not None:  # D-198
            out["aspiration"] = _fitted_aspiration(traj, cycles, va, voiced, white, fitted_aspiration, asp_tract, fs)
        elif turbulence is not None:  # D-197
            out["aspiration"] = asp_tract(np.diff(_turbulence_flow(traj, cycles, va, turbulence, fs), prepend=0.0))
        else:
            out["aspiration"] = aspiration_component(
                white, mod, va, voiced, tilt_db_oct=asp_tilt_db_oct, tract=asp_tract, hnr_db=hnr_db, fs=fs)
    wa = _per_sample(traj.whisper_amp)
    if wa.any():
        white = rng.standard_normal(n + 1)
        out["whisper"] = whisper_component(
            white, wa, tilt_db_oct=whisper_tilt_db_oct, tract=lambda x: tract_filter(x, traj, fs), fs=fs,
            level=whisper_level)
    fa = _per_sample(traj.fric_amp)
    if fa.any():
        sos = butter(4, rng.uniform(2000, 5000), "highpass", fs=fs, output="sos")
        out["frication"] = sosfilt(sos, rng.standard_normal(n)) * fa * 0.05
    out["total"] = sum(v for k, v in out.items() if k not in ("cycles",))
    return out
