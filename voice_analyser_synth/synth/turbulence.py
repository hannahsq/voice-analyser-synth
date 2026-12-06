"""Glottal turbulence without a flow loop (D-197): CHIMERA's model (`kl._run`, `interactive._render`) driven by a glottal
area and the static flow it passes, for engines that have no glottal flow of their own (the cascade).

Per sample: white noise (uniform, unit variance) through a first-order 300 Hz high-pass and a two-pole 3.5 kHz low-pass
(the same one-pole recursions as KL's), gated by (Re^2 - Re_c^2) / (1 + (Re^2 - Re_c^2) / sat) above Re_c 1800
(saturating towards 12000), Re = 2 U / (nu sqrt(pi A)) from the area A and the flow U, times the gain with CHIMERA's
rate normalisation sqrt(96000 / fs). In KL and the tube this is a pressure source whose effect on the flow the loop
works out; here there is no loop, so the result is used as flow noise (`voice.synthesize`: first-differenced and through
the tract) and its level is calibrated (D-197), not derived.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

RE_C = 1800.0
RE_SAT = 12000.0


def reynolds(area_cm2: np.ndarray, flow_cm3s: np.ndarray) -> np.ndarray:
    """Re = 2 U / (nu sqrt(pi A)) per sample; 0 where the area is 0."""
    from .tube import MU, RHO

    a = np.asarray(area_cm2, float)
    u = np.abs(np.asarray(flow_cm3s, float))
    return np.where(a > 1e-9, 2.0 * u / ((MU / RHO) * np.sqrt(np.pi * np.maximum(a, 1e-9))), 0.0)


def gate(re: np.ndarray) -> np.ndarray:
    """(Re^2 - Re_c^2) / (1 + (Re^2 - Re_c^2) / sat) above Re_c, 0 below (`kl._run`'s)."""
    x = np.maximum(np.asarray(re, float) ** 2 - RE_C ** 2, 0.0)
    return x / (1.0 + x / (RE_SAT ** 2 - RE_C ** 2))


def band_noise(n: int, seed: int, fs: float = 16000.0) -> np.ndarray:
    """CHIMERA's noise: uniform white noise (unit variance) through the 300 Hz high-pass and the two-pole 3.5 kHz
    low-pass, as `kl._run`'s recursions."""
    w = np.random.default_rng(int(seed)).uniform(-1.0, 1.0, n) * 1.732
    a = np.exp(-2.0 * np.pi * 300.0 / fs)
    b = 1.0 - np.exp(-2.0 * np.pi * 3500.0 / fs)
    hp = w - lfilter([1.0 - a], [1.0, -a], w)
    l1 = lfilter([b], [1.0, -(1.0 - b)], hp)
    return lfilter([b], [1.0, -(1.0 - b)], l1)


def pressure_noise(area_cm2: np.ndarray, flow_cm3s: np.ndarray, gain: float, seed: int, fs: float = 16000.0
                   ) -> np.ndarray:
    """The turbulence per sample: gain x CHIMERA's rate normalisation x the gate at each sample's Re x the band noise."""
    n = len(area_cm2)
    return gain * np.sqrt(96000.0 / fs) * gate(reynolds(area_cm2, flow_cm3s)) * band_noise(n, seed, fs)
