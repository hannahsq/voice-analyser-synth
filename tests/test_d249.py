"""D-249: the close-vowel tract prior (vowel_dist="close", vowel_jitter, tube_min_area_cm2). Off by default; these check
that the defaults reproduce earlier clips and that the opt-in draws close vowels the box almost never draws."""
from dataclasses import replace

import numpy as np

from voice_analyser_synth.synth import sampler, tract, tube
from voice_analyser_synth.synth.sampler import SynthConfig

BASE = SynthConfig(p_tube=1.0, duration_s=(1.0, 1.2))
SEED = 9249


def _same(a, b):
    assert np.array_equal(a.audio, b.audio)
    for k in a.labels:
        np.testing.assert_array_equal(a.labels[k], b.labels[k], err_msg=k)


def test_explicit_defaults_reproduce():
    """Setting the new fields to their defaults (box and conversational alike) leaves the clip unchanged."""
    for dist in ("box", "conversational"):
        base = replace(BASE, vowel_dist=dist)
        cfg = replace(base, vowel_jitter=0.15, tube_min_area_cm2=0.1)
        for i in range(2):
            _same(sampler.generate(i, cfg, SEED), sampler.generate(i, base, SEED))


def test_close_changes_the_tract_only():
    """The close prior changes the tube targets' q but no draw before them (f0 and length unchanged)."""
    cfg = replace(BASE, vowel_dist="close", vowel_jitter=0.10, tube_min_area_cm2=0.02)
    a, b = sampler.generate(0, cfg, SEED), sampler.generate(0, BASE, SEED)
    np.testing.assert_array_equal(a.labels["f0"], b.labels["f0"])
    assert a.meta["tube"]["speaker"] == b.meta["tube"]["speaker"]
    qa = [t["q1"] for t in a.meta["tube"]["targets"]]
    qb = [t["q1"] for t in b.meta["tube"]["targets"]]
    assert qa != qb


def test_close_reaches_close_vowels():
    """At a man's length, the close prior draws /i/- and /u/-like F1 (< 330 Hz) several times as often as the box."""
    rng_b, rng_c = np.random.default_rng(1), np.random.default_rng(1)
    spk = tube.sample_speaker(np.random.default_rng(2), 17.5)
    qd = tube.vowel_q_sampler(tube.CLOSE_VOWELS, tube.vowel_centres(17.5), jitter=0.10)
    f1b = [tube.sample_target(rng_b, spk, tract.N_POLES, tract.F_MAX_HZ, 0.0)[0][0] for _ in range(300)]
    f1c = [tube.sample_target(rng_c, spk, tract.N_POLES, tract.F_MAX_HZ, 0.0, q_draw=qd, min_area_cm2=0.02)[0][0]
           for _ in range(300)]
    nb, nc = np.sum(np.array(f1b) < 330), np.sum(np.array(f1c) < 330)
    assert nc >= max(3 * nb, 15), (nb, nc)
