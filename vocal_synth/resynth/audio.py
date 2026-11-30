"""Audio loading and analysis-cache naming for resynthesis, moved from voice-analyser's `resynth/corpus.py` (D-164);
the rest of that module runs a teacher over corpora and stays in voice-analyser."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np

from .render import FS


def load_audio(path: str | Path) -> np.ndarray:
    """Mono float64 at 16 kHz."""
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != FS:
        r = Fraction(FS, sr)
        x = resample_poly(x, r.numerator, r.denominator)
    return x


def _analysis_name(path: str) -> str:
    return path.replace("/", "__").rsplit(".", 1)[0] + ".npz"
