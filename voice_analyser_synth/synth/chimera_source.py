"""CHIMERA's parametric glottal source, ported as a glottal *area* track for the KL waveguide (`kl.render`'s ag_cm2).

An option of `kl_set` (`p_chimera_pulse`, D-189; voice-analyser's D-188 tested it first): voice-analyser's D-186 found CHIMERA's
renders closer to real voices' spectral tilt, HF level and H1-H2 than KL's or the tube's. CHIMERA's source, like KL's,
only prescribes the glottal area; the flow comes from the airway (Bernoulli, viscous loss, the tract's load). So this
port swaps only the pulse, and KL computes the flow as it always does.

Ported from CHIMERA (commit 6259e88): `src/sources/glottis.rs` (`ParametricGlottis::next`, `shape`), `src/math.rs`
(`Drift`, `smoothstep`), and the parameter mapping in `src/voice/human_voice.rs` (`apply_source`, whose defaults are
not glottis.rs's: open quotient 0.60, closure sharpness 0.2, a posterior chink of 0.0125 cm^2 and an abduction of
0.00225 cm^2, both always open). Left out: vibrato, fry, diplophonia, chaos and the forced closure (all off at
CHIMERA's defaults); random draws come from numpy, not CHIMERA's mulberry32, so jitter, shimmer and drift are the same
processes but not the same numbers.

One difference from CHIMERA: its voicing gate reads the transglottal pressure the airway computes each sample. KL's
area is computed before the waveguide runs, so the gate here reads `dp`, a pressure track the caller supplies (the
lung pressure, normally); a gate that closes when the supraglottal pressure rises (voiced stops) is not reproduced.

CHIMERA's licence (MIT):

    Copyright (c) 2026 Jameson Hodge

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
    to permit persons to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial portions of
    the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
    THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
    CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
    IN THE SOFTWARE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

CM_H2O = 980.665  # dyn/cm^2
THRESHOLD_CMH2O = 2.5


@dataclass(frozen=True)
class ChimeraSource:
    """`GlottisParams` (the fields this port uses). Areas in cm^2, jitter and shimmer as fractions, drift in cents."""
    amplitude: float = 0.16
    abduction: float = 0.0
    chink: float = 0.006
    open_quotient: float = 0.62
    skew: float = 0.62
    closure_sharpness: float = 0.6
    effort: float = 0.7
    jitter: float = 0.004
    shimmer: float = 0.03
    drift: float = 6.0

    @classmethod
    def from_voice(cls, pressure_cmh2o: float = 8.0, breathiness: float = 0.15, tension: float = 0.5,
                   roughness: float = 0.1, brightness: float = 0.25, drift: float = 5.0, body_scale: float = 1.0
                   ) -> "ChimeraSource":
        """`HumanVoice::apply_source` (voiced); the defaults are CHIMERA's `DEFAULT_SOURCE` and its adult male body."""
        k2 = body_scale * body_scale
        bright = brightness - 0.25
        by_tension = 0.4 * tension + 1.375 * max(0.0, tension - 0.6)
        return cls(amplitude=0.17 * k2, abduction=0.1 * breathiness * breathiness * k2,
                   chink=(0.008 + 0.03 * breathiness) * k2, open_quotient=0.78 - 0.36 * tension,
                   skew=0.56 + 0.16 * tension + 0.2 * bright,
                   closure_sharpness=float(np.clip(by_tension + 0.8 * bright, 0.0, 1.0)),
                   effort=float(np.clip((abs(pressure_cmh2o) - 3.0) / 10.0, 0.0, 1.0)),
                   jitter=0.0021 + 0.0245 * roughness, shimmer=0.02 + 0.22 * roughness, drift=drift)

    def steady(self) -> "ChimeraSource":
        """No jitter, shimmer or drift (for comparisons with sources that have none)."""
        from dataclasses import replace
        return replace(self, jitter=0.0, shimmer=0.0, drift=0.0)


@njit(cache=True)
def _shape(ph, oq, skew, sharp):
    """Normalised area pulse (0-1) at cycle phase ph (glottis.rs `shape`)."""
    if ph >= oq:
        return 0.0
    t = ph / oq
    s = min(max(skew, 0.3), 0.9)
    if t < s:
        return 0.5 - 0.5 * np.cos(np.pi * t / s)
    u = (t - s) / (1.0 - s)
    soft = 0.5 + 0.5 * np.cos(np.pi * u)
    hard = np.cos(0.5 * np.pi * u)
    return soft + (hard - soft) * sharp


@njit(cache=True)
def _smoothstep(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True)
def _run(f0, dp, fs, amp, abduction, chink, oq0, skew, sharp, effort, jitter, shimmer, drift_cents, g_cyc, g_drift,
         drift_block=32):
    n = len(f0)
    area, voicing, phase_out = np.empty(n), np.empty(n), np.empty(n)
    dp_coef = 1.0 - np.exp(-2.0 * np.pi * 30.0 / fs)
    voice_coef = 1.0 - np.exp(-2.0 * np.pi * 25.0 / fs)
    sm = 1.0 - np.exp(-1.0 / (0.004 * fs))
    thr = THRESHOLD_CMH2O * CM_H2O
    da = np.empty(3)
    for i in range(3):
        da[i] = np.exp(-2.0 * np.pi * 0.3 * 3.0 ** i / (fs / drift_block))
    dy = np.zeros(3)
    phase, cyc_amp, cyc_scale, k_cyc, k_drift = 0.0, 1.0, 1.0, 0, 0
    pitch, drift_counter = 1.0, 0
    dp_sm, v_sm, static_sm, amp_sm = 0.0, 0.0, 0.0, 0.0
    oq = min(max(oq0 - 0.18 * (effort - 0.5), 0.25), 0.98)
    for t in range(n):
        dp_sm += dp_coef * (dp[t] - dp_sm)
        drift_counter -= 1
        if drift_counter <= 0:  # Drift(fs / 32, 0.3 Hz): three one-pole bands at 0.3, 0.9, 2.7 Hz
            drift_counter = drift_block
            s = 0.0
            for i in range(3):
                dy[i] = da[i] * dy[i] + np.sqrt(1.0 - da[i] * da[i]) * g_drift[k_drift, i]
                s += dy[i] / (i + 1.0)
            k_drift += 1
            pitch = 2.0 ** (drift_cents * (s / 1.4) / 1200.0)
        f = f0[t] * pitch
        gate = _smoothstep(0.8 * thr, 1.6 * thr, dp_sm) * (1.0 - _smoothstep(0.08, 0.22, static_sm - chink))
        v_sm += voice_coef * (gate - v_sm)
        phase += f / fs / cyc_scale
        if phase >= 1.0:
            phase -= 1.0
            cyc_scale = min(max(1.0 + jitter * g_cyc[k_cyc, 0], 0.55), 1.8)
            cyc_amp = max(0.12, 1.0 + shimmer * g_cyc[k_cyc, 1])
            k_cyc += 1
        amp_sm += sm * (amp * (0.45 + 0.75 * effort) - amp_sm)
        static_sm += sm * (abduction + chink - static_sm)
        area[t] = max(0.0, amp_sm * cyc_amp * v_sm * _shape(phase, oq, skew, sharp) + static_sm)
        voicing[t] = v_sm
        phase_out[t] = phase
    return area, voicing, phase_out


def area_track(f0_hz: np.ndarray, dp: np.ndarray | float, src: ChimeraSource, fs: float = 16000.0, seed: int = 0,
               rate: int = 1) -> dict:
    """Glottal area per sample (cm^2) from a per-sample f0 (Hz) and the pressure the voicing gate reads (dyn/cm^2,
    per sample or one value). Returns `area`, `voicing` (the gate, 0-1) and `phase` (cycle phase, 0-1). rate (D-285):
    f0 and dp are given at rate x fs (every rate-th sample on the fs grid) and the track runs there; the draws are the
    same as at fs (their counts from the fs grid) and the drift keeps its time scale (blocks of 32 x rate samples)."""
    r = int(rate)
    f0 = np.asarray(f0_hz, float)
    n = len(f0)
    dpa = np.broadcast_to(np.asarray(dp, float), (n,)).astype(float)
    rng = np.random.default_rng(seed)
    n_fs = -(-n // r)  # samples on the fs grid
    n_cyc = int(np.sum(f0[::r]) / fs * 1.5) + 16
    g_cyc = rng.standard_normal((n_cyc, 2))
    g_drift = rng.standard_normal((n_fs // 32 + 2, 3))
    area, voicing, phase = _run(f0, dpa, float(fs) * r, src.amplitude, src.abduction, src.chink, src.open_quotient,
                                src.skew, src.closure_sharpness, src.effort, src.jitter, src.shimmer, src.drift,
                                g_cyc, g_drift, 32 * r)
    return {"area": area, "voicing": voicing, "phase": phase}
