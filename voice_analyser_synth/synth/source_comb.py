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


def comb_complex(area_period: np.ndarray, pressure: float, depth_cm: float, length_cm: float,
                 k_max: int = 40) -> np.ndarray:
    """The complex comb c_k (k = 1..k_max) of one period of glottal area sampled uniformly over the period, phase 0 at
    the period's first sample (as `glottal.source_coefficients`: c_k = integral of E(t) exp(-2 pi i k t) dt)."""
    u = flow_from_area(area_period, pressure, depth_cm, length_cm)
    n = len(u)
    e = (np.roll(u, -1) - np.roll(u, 1)) * (n / 2.0)  # d/dt with T0 = 1 (periodic central difference)
    if e.min() >= 0:
        return np.full(k_max, np.nan + 0j)
    e = e / -e.min()
    return np.fft.rfft(e)[1:k_max + 1] / n


def comb_db(area_period: np.ndarray, pressure: float, depth_cm: float, length_cm: float, k_max: int = 40) -> np.ndarray:
    """The comb (dB, k = 1..k_max) of one period of glottal area sampled uniformly over the period."""
    c = comb_complex(area_period, pressure, depth_cm, length_cm, k_max)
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


def lf_area_comb(rd: float, glottis, k_max: int = 40, factors: tuple[float, float, float] | None = None) -> np.ndarray:
    """KL's LF-derived area (`interactive.lf_area_pulse`) with its closed-phase gap, as `glottal_area_track` (sq None);
    factors (D-199): (Ra, Rg, Rk) off Fant's line."""
    from .coupling import gap_from_open_quotient
    from .glottal import open_phase
    from .interactive import lf_area_pulse

    ph = np.arange(N_PERIOD) / N_PERIOD
    gap = float(gap_from_open_quotient(open_phase(float(rd)), glottis.gap_offset))
    area = glottis.peak_area_cm2 * (gap + (1.0 - gap) * lf_area_pulse(ph, float(rd), glottis, factors))
    return comb_db(area, glottis.pressure, glottis.depth_cm, glottis.length_cm, k_max)


def chimera_comb(src, glottis, k_max: int = 40) -> np.ndarray:
    """CHIMERA's pulse (`chimera_source`, steady): its vibrating area at full effort scaling plus its always-open area."""
    area, _ = _chimera_area(src)
    return comb_db(area, glottis.pressure, glottis.depth_cm, glottis.length_cm, k_max)


CASCADE_LEVELS = np.arange(1, 9) / 8.0  # D-195: envelope levels the cascade's CHIMERA comb is tabulated at
CASCADE_K = 256  # the cascade's largest harmonic count (`voice.synthesize`)


def _chimera_area(src, n: int = N_PERIOD) -> tuple[np.ndarray, float]:
    """One steady period of CHIMERA's area (cm^2) and its effective open quotient (`chimera_comb`'s period)."""
    from .chimera_source import _shape

    ph = np.arange(n) / n
    oq = min(max(src.open_quotient - 0.18 * (src.effort - 0.5), 0.25), 0.98)
    shape = np.array([_shape(p, oq, src.skew, src.closure_sharpness) for p in ph])
    return src.amplitude * (0.45 + 0.75 * src.effort) * shape + src.abduction + src.chink, oq


def chimera_cascade_table(tension: float, breathiness: float, body_scale: float, glottis,
                          k_max: int = CASCADE_K) -> dict:
    """D-195: CHIMERA's steady pulse as the cascade's source, tabulated over `CASCADE_LEVELS`: at level l, CHIMERA's
    parameters at the clip's lung pressure times l (`ChimeraSource.from_voice`: its effort follows the pressure) and the
    flow law at that pressure. Returns `levels`, `coefs` (L, k_max) complex (D-189's rule: main excitation -1) and `te`
    (L,) the open quotient (the aspiration's open phase)."""
    from .chimera_source import CM_H2O, ChimeraSource

    coefs, te = [], []
    for lv in CASCADE_LEVELS:
        p = glottis.pressure * lv
        src = ChimeraSource.from_voice(p / CM_H2O, breathiness=breathiness, tension=tension, body_scale=body_scale)
        area, oq = _chimera_area(src)
        coefs.append(comb_complex(area, p, glottis.depth_cm, glottis.length_cm, k_max))
        te.append(oq)
    return {"levels": CASCADE_LEVELS.copy(), "coefs": np.array(coefs), "te": np.array(te)}


def chimera_cascade_frames(table: dict, level: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame complex coefficients and open quotient at each frame's envelope level (0-1, clipped to the table):
    log magnitude, phase (unwrapped along the levels) and open quotient interpolated linearly in the level."""
    lv, c = table["levels"], table["coefs"]
    x = np.clip(np.asarray(level, float), lv[0], lv[-1])
    pos = np.interp(x, lv, np.arange(len(lv)))
    i0 = np.clip(np.floor(pos).astype(int), 0, len(lv) - 2)
    w = (pos - i0)[:, None]
    lm, ph = np.log(np.abs(c) + 1e-300), np.unwrap(np.angle(c), axis=0)
    out = np.exp((1 - w) * lm[i0] + w * lm[i0 + 1] + 1j * ((1 - w) * ph[i0] + w * ph[i0 + 1]))
    return out, np.interp(x, lv, table["te"])


# ---------------------------------------------------------------- D-196 stage 2: Rosenberg's pulse on the cascade


def _rosenberg_area(rd: float, sq: float, glottis, n: int = N_PERIOD) -> np.ndarray:
    """One period of the Rosenberg area pulse with its closed-phase gap (cm^2), as `rosenberg_comb`'s (no return)."""
    from .coupling import gap_from_open_quotient
    from .glottal import open_phase
    from .interactive import area_pulse

    ph = np.arange(n) / n
    te = open_phase(float(rd))
    gap = float(gap_from_open_quotient(te, glottis.gap_offset))
    return glottis.peak_area_cm2 * (gap + (1.0 - gap) * area_pulse(ph, te, sq, 0.0, 1.0, 0.0))


def rosenberg_cascade_frames(rd: np.ndarray, sq: float, glottis, k_max: int = CASCADE_K) -> tuple[np.ndarray, np.ndarray]:
    """D-196: Rosenberg's area pulse as the cascade's source, as D-195's CHIMERA option: per frame, the complex comb of
    the area at the frame's Rd (rounded to 0.01) and the clip's speed quotient through the flow law at the glottis's
    pressure, and the open quotient (LF te at the frame's Rd, the aspiration's open phase)."""
    from .glottal import open_phase

    r = np.round(np.asarray(rd, float), 2)
    tab = {v: comb_complex(_rosenberg_area(v, sq, glottis), glottis.pressure, glottis.depth_cm, glottis.length_cm, k_max)
           for v in np.unique(r)}
    return np.array([tab[v] for v in r]), np.array([open_phase(float(v)) for v in r])


def _peak1(x: np.ndarray) -> np.ndarray:
    x = np.maximum(x - x.min(), 0.0)
    return x / x.max() if x.max() > 0 else x


def rosenberg_flow_period(rd: float, sq: float, glottis, n: int = 2048) -> np.ndarray:
    """D-196: one period of the Rosenberg pulse's flow (no load), min 0 and peak 1: the fitted aspiration's timing g."""
    return _peak1(flow_from_area(_rosenberg_area(rd, sq, glottis, n), glottis.pressure, glottis.depth_cm, glottis.length_cm))


def chimera_flow_period(tension: float, breathiness: float, body_scale: float, glottis, n: int = 2048) -> np.ndarray:
    """D-196: one period of CHIMERA's steady flow at the glottis's pressure (no load), min 0 and peak 1."""
    from .chimera_source import CM_H2O, ChimeraSource

    src = ChimeraSource.from_voice(glottis.pressure / CM_H2O, breathiness=breathiness, tension=tension, body_scale=body_scale)
    area, _ = _chimera_area(src, n)
    return _peak1(flow_from_area(area, glottis.pressure, glottis.depth_cm, glottis.length_cm))
