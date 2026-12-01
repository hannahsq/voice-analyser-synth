# voice-analyser-synth

Procedural voice synthesis with exact labels: f0, voicing, formants F1-F4 with bandwidths, and source parameters, from
three synthesisers:
- a resonator cascade;
- an interactive tube with source-tract coupling;
- a Klatt-style (KL) set.

It also has a channel model (microphones, band-limiting, codecs, reverberation, noise) and an analysis-resynthesis
render path, which re-renders real recordings with known tracks.

This was split from [voice-analyser](https://github.com/hannahsq/voice-analyser) at its `m3-accept` tag (commit
`8f8bb83`; decision D-164 in that repo's `docs/decisions.md`), with the history of the moved files kept. Commit messages
before the split refer to voice-analyser's decision log (D-xxx).

## The contract

`tests/test_synth_golden.py` hashes a matrix of clips across every engine and noise branch, covering the audio, the
labels and the metadata.
- **Cascade and tube are frozen.** Training sets and the hard-case suite were rendered from them, so a change must leave
  their default cases identical.
- **KL records current behaviour** and may be regenerated, on purpose and with a reason:

      python tests/test_synth_golden.py write --reason "what changed and why"

## Install and test

    pip install -e ".[dev]"
    python -m pytest -q

Packages: `voice_analyser_synth.synth` (the synthesisers, sampler, channel, codecs, shards), `voice_analyser_synth.resynth` (inverse
filtering, track smoothing and perturbation, rendering) and `voice_analyser_synth.backend` (harmonic amplitudes, formant
corrections, slope, VTL).

## Licence

MIT (`LICENSE`).
