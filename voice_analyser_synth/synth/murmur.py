"""Nasal murmur targets for the Kelly-Lochbaum waveguide (D-169): oral closures anchored on measured area functions.

Anchors: Story, Titze & Hoffman (1996), JASA 100(1), 537-554, Table III: one adult man (the speaker whose vowels
Story's 2005 modes, `tube.OMEGA` / `PHI1` / `PHI2`, describe), MRI, sustained /m/, /n/ and /ŋ/ on 44 sections of
0.396825 cm (17.46 cm), glottis to lips. Closed sections are 0 in the table: /m/ sections 42-44 (the lips), /n/ 35-40
(alveolar; the cavity behind the lips stays in front of it, cut off from the sound), /ŋ/ 28-34 (velar). Through the
continuous tube model their nostril outputs have first zeros at about 936, 2257 and 3936 Hz (voice-analyser's
`scripts/analysis/murmur_refit.py`), the /m/ < /n/ < /ŋ/ order of Fujimura's (1962) measurements. Story's (2005)
tier II parameters for the same shapes put the zeros far off, which is why the measured shapes are the anchors.

A murmur target for a speaker (`murmur_shape`):
- the anchor's diameters, blended toward a context vowel's tier I diameters (`tube.vowel_areas` at Story's Omega,
  the anchor's own frame) by w(x) = w * clip((dist - 2) / 4, 0, 1), dist being the number of sections to the nearest
  closed one: the closure and two sections either side keep the anchor, the blend is full six sections away. w is
  drawn up to CONTEXT_MAX: the tongue body is free behind closed lips, so /m/ can take the whole vowel; /n/ and /ŋ/
  keep half of the anchor's shape. At Story's size over the 11 vowel centres (D-169's calibration), with the sampler's
  port (`branches.port_position_cm`, 8.7 cm) on the waveguide's sections, first zeros span about 610-1200 Hz (/m/)
  and 2000-3060 (/n/), and /ŋ/'s lies above 5 kHz; with the 8 cm port STH96's text gives, on Story's sections, about
  490-1090, 1650-2780 and 3650-4860. The zeros follow the port-to-closure distance, so the port's place matters as
  much as the shape (the sampler's port sits 0.7 cm above STH96's);
- then the speaker: the diameters times `omega_warp` (another speaker's tract, here applied to the whole shape so the
  closure stays exactly closed), areas times `area_scale`, the pharynx ratio and tract length as `tube.build_shape`
  sets them, and tier III larynx and lip length changes.
"""

from __future__ import annotations

import numpy as np

from .tube import N_SECTIONS, PHARYNX_SECTIONS, TubeShape, TubeSpeaker, length_function, vowel_areas

# Story, Titze & Hoffman (1996) Table III (cm^2), glottis to lips; /n/ and /ŋ/ port areas per the text (1.09, 1.26)
STH96_NASALS = {
    "m": [0.57, 0.57, 0.21, 0.58, 2.18, 3.15, 2.96, 2.89, 3.7, 4.21, 3.57, 3.59, 2.97, 3.17, 3.25, 2.58, 2.74, 2.77,
          2.49, 2.93, 3.33, 2.27, 2.57, 2.17, 1.84, 1.98, 1.73, 1.43, 1.73, 2.08, 2.32, 2.84, 3.51, 4.25, 4.79, 4.61,
          4.07, 3.64, 2.84, 1.42, 0.29, 0.0, 0.0, 0.0],
    "n": [0.26, 0.24, 0.17, 0.21, 0.15, 0.36, 1.37, 1.66, 1.35, 0.9, 0.71, 0.93, 1.41, 2.07, 2.12, 2.04, 2.16, 2.36,
          2.52, 2.88, 2.3, 1.93, 1.77, 0.96, 0.89, 1.22, 1.3, 1.3, 1.14, 0.77, 0.34, 0.15, 0.22, 0.21, 0.0, 0.0, 0.0,
          0.0, 0.0, 0.0, 1.59, 1.6, 1.69, 1.17],
    "ng": [0.51, 0.47, 0.45, 0.3, 0.48, 0.67, 0.83, 0.96, 1.43, 1.14, 0.84, 0.69, 0.82, 0.86, 0.57, 0.81, 1.0, 0.66,
           0.8, 0.97, 0.78, 0.58, 0.46, 0.44, 0.47, 0.41, 0.11, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.18, 4.72, 6.86,
           8.58, 8.76, 7.21, 4.92, 3.21, 2.17, 1.41],
}
STH96_PORT_CM2 = {"m": 1.04, "n": 1.09, "ng": 1.26}
PLACES = ("m", "n", "ng")
CONTEXT_MAX = {"m": 1.0, "n": 0.5, "ng": 0.5}
KEEP_SECTIONS, BLEND_SECTIONS = 2, 4  # w(x) ramps from 0 at KEEP_SECTIONS to w at KEEP + BLEND sections from the closure


def context_ramp(place: str) -> np.ndarray:
    """Per section, the fraction of the context weight applied (0 at and next to the closure, 1 far from it)."""
    a = np.asarray(STH96_NASALS[place])
    closed = np.flatnonzero(a <= 0.0)
    dist = np.min(np.abs(np.arange(N_SECTIONS)[:, None] - closed[None, :]), 1)
    return np.clip((dist - KEEP_SECTIONS) / BLEND_SECTIONS, 0.0, 1.0)


def murmur_shape(place: str, spk: TubeSpeaker, context_q: tuple[float, float] | None = None, w: float = 0.0,
                 pg: float = 0.0, pm: float = 0.0) -> TubeShape:
    """A murmur target (module docstring): the place's anchor blended by w toward the context vowel (q1, q2) away from
    the closure, then warped and scaled to the speaker. Closed sections are exactly 0 (`kl.render(..., closable=True)`)."""
    a = np.asarray(STH96_NASALS[place], float)
    closed = a <= 0.0
    d = np.sqrt(4.0 * a / np.pi)
    if context_q is not None and w > 0.0:
        wr = w * context_ramp(place)
        d = (1.0 - wr) * d + wr * np.sqrt(4.0 * vowel_areas(*context_q) / np.pi)
    d = np.where(closed, 0.0, d * spk.omega_warp)
    seg = np.where(np.arange(N_SECTIONS) < PHARYNX_SECTIONS, spk.pharynx_ratio, 1.0)
    lengths = length_function(seg * spk.length_cm / seg.sum(), pg, pm)
    return TubeShape(np.pi / 4.0 * d * d * spk.area_scale, lengths, spk.perimeter_factor)
