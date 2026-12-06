"""labels=False (D-196): the pole searches skipped, the audio and every draw unchanged."""

from dataclasses import replace

import numpy as np

from voice_analyser_synth.synth import kl_set, sampler


def test_kl_labels_off_keeps_the_audio():
    cfg = kl_set.KLSetConfig(synth=replace(sampler.SynthConfig(), p_tube=1.0, duration_s=(1.0, 1.0)))
    for i in (0, 3):
        a, b = kl_set.generate(i, cfg, 11), kl_set.generate(i, cfg, 11, labels=False)
        assert np.array_equal(a.audio, b.audio) and np.array_equal(a.labels["f0"], b.labels["f0"])
        assert np.isfinite(a.labels["formants"]).any() and not np.isfinite(b.labels["formants"]).any()


def test_sampler_labels_off_keeps_the_audio():
    for p_int in (0.0, 1.0):
        cfg = replace(sampler.SynthConfig(), p_tube=1.0, p_interactive=p_int, duration_s=(1.0, 1.0))
        a, b = sampler.generate(2, cfg, 11), sampler.generate(2, cfg, 11, labels=False)
        assert np.array_equal(a.audio, b.audio)
        assert np.array_equal(a.labels["voiced"], b.labels["voiced"])
