"""Harmonic-comb source labels for area-driven sources (D-189).

The cascade's source label (`glottal.source_h_db`) is the harmonic comb of LF's flow derivative: c_k = integral over one
period of E(t) exp(-2 pi i k t) dt, with T0 = 1 and E scaled so its main excitation (its most negative value) is -1,
levels 20 log10 |c_k|. Area-driven sources (KL's Rosenberg, LF-derived and CHIMERA pulses) get the same label from the
flow their area gives without the tract: one nominal period of the area (no jitter or shimmer, full voice envelope)
through the static glottal flow law at the clip's pressure (as `interactive.lf_area_pulse`: KT rho U^2 / (2 A^2) +
12 mu d lg^2 U / A^3 = P), differentiated, scaled, harmonics. The interaction the tract adds isn't in the label, as LF on
the cascade has none. Without KL's closed-phase gap, the LF-derived area reproduces LF's own table (the area was built
so its uncoupled flow is LF's; D-187), which the tests check. With the gap (as `kl_set` renders it) it doesn't: an open
glottis keeps the whole cycle in the Bernoulli regime and changes the comb (1-9 dB on the first harmonics), so KL's LF
clips are labelled by the rule, not by LF's table.
"""

from __future__ import annotations

import numpy as np

N_PERIOD = 4096  # samples per period: area pulses have corners, so their combs fall slowly; ample for k <= 40


def flow_from_area(area_cm2: np.ndarray, pressure: float, depth_cm: float, length_cm: float) -> np.ndarray:
    """Static flow (cm^3/s) through the glottis at transglottal pressure (dyn/cm^2): the positive root of
    KT rho U^2 / (2 A^2) + kv U / A^3 = P; zero where the area is zero."""
    from .interactive import KT
    from .tube import MU, RHO

    a = np.asarray(area_cm2, float)
    ka, kv = KT * RHO / 2.0, 12.0 * MU * depth_cm * length_cm ** 2
    safe = np.maximum(a, 1e-30)
    qa, qb = ka / safe ** 2, kv / safe ** 3
    u = 2.0 * pressure / (qb + np.sqrt(qb * qb + 4.0 * qa * pressure))
    return np.where(a > 0, u, 0.0)


def comb_db(area_period: np.ndarray, pressure: float, depth_cm: float, length_cm: float, k_max: int = 40) -> np.ndarray:
    """The comb (dB, k = 1..k_max) of one period of glottal area sampled uniformly over the period."""
    u = flow_from_area(area_period, pressure, depth_cm, length_cm)
    n = len(u)
    e = (np.roll(u, -1) - np.roll(u, 1)) * (n / 2.0)  # d/dt with T0 = 1 (periodic central difference)
    if e.min() >= 0:
        return np.full(k_max, np.nan)
    e = e / -e.min()
    c = np.fft.rfft(e)[1:k_max + 1] / n
    return 20.0 * np.log10(np.abs(c) + 1e-300)


def rosenberg_comb(rd: float, sq: float, glottis, ret: bool = False, k_max: int = 40, closure: float = 1.0) -> np.ndarray:
    """KL's Rosenberg area pulse (`interactive.glottal_area_track` with sq): open phase from Rd (LF te), the closed-phase
    gap from it (`coupling.gap_from_open_quotient`), the return fraction if `ret`, the closure sharpness (the
    interactive tube's `interactive_closure` draw; 1 = Rosenberg's)."""
    from .coupling import gap_from_open_quotient
    from .glottal import open_phase
    from .interactive import area_pulse, return_fraction

    ph = np.arange(N_PERIOD) / N_PERIOD
    te = open_phase(float(rd))
    gap = float(gap_from_open_quotient(te, glottis.gap_offset))
    pulse = area_pulse(ph, te, sq, 0.0, closure, float(return_fraction(float(rd))) if ret else 0.0)
    area = glottis.peak_area_cm2 * (gap + (1.0 - gap) * pulse)
    return comb_db(area, glottis.pressure, glottis.depth_cm, glottis.length_cm, k_max)


def lf_area_comb(rd: float, glottis, k_max: int = 40) -> np.ndarray:
    """KL's LF-derived area (`interactive.lf_area_pulse`) with its closed-phase gap, as `glottal_area_track` (sq None)."""
    from .coupling import gap_from_open_quotient
    from .glottal import open_phase
    from .interactive import lf_area_pulse

    ph = np.arange(N_PERIOD) / N_PERIOD
    gap = float(gap_from_open_quotient(open_phase(float(rd)), glottis.gap_offset))
    area = glottis.peak_area_cm2 * (gap + (1.0 - gap) * lf_area_pulse(ph, float(rd), glottis))
    return comb_db(area, glottis.pressure, glottis.depth_cm, glottis.length_cm, k_max)


def chimera_comb(src, glottis, k_max: int = 40) -> np.ndarray:
    """CHIMERA's pulse (`chimera_source`, steady): its vibrating area at full effort scaling plus its always-open area."""
    from .chimera_source import _shape

    ph = np.arange(N_PERIOD) / N_PERIOD
    oq = min(max(src.open_quotient - 0.18 * (src.effort - 0.5), 0.25), 0.98)
    shape = np.array([_shape(p, oq, src.skew, src.closure_sharpness) for p in ph])
    area = src.amplitude * (0.45 + 0.75 * src.effort) * shape + src.abduction + src.chink
    return comb_db(area, glottis.pressure, glottis.depth_cm, glottis.length_cm, k_max)
