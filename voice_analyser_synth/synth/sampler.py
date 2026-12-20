"""Random clip sampler: trajectories, audio and per-frame labels (plan §5.1).

`generate(index, cfg, seed)` is deterministic: the RNG is seeded from (seed, index), so any
clip can be regenerated on its own. Labels are emitted per 10 ms frame (frame i at
t = i * hop), read off the same control trajectories the audio was rendered from.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from . import coupling, tract, tube
from . import interactive as interactive_source
from .glottal import RD_MAX, RD_MIN, source_h_db
from .voice import CTRL, FS, Trajectories, synthesize

N_LABEL_FORMANTS = tract.N_POLES  # all oral poles are labelled (NaN where absent); training uses F1-F6 at most
N_SOURCE_HARMONICS = 8


@dataclass
class SynthConfig:
    duration_s: tuple[float, float] = (2.0, 4.0)
    hop_s: float = 0.010
    length_cm: tuple[float, float] = (10.0, 20.0)
    p_length_from_f0: float = 0.5  # otherwise L uniform over length_cm whatever the f0 (broad, partly unphysiological coverage)
    # f0-coupled L = 17.5 - slope * log2(min(centre, cap) / 110) + N(0, sd), redrawn (not clipped) into length_cm
    length_f0_slope_cm: float = 2.5
    length_f0_sd_cm: float = 1.5
    length_f0_cap_hz: float | None = 350.0  # above this f0 the coupled length stops shrinking (adult singers)
    length_redraw: bool = True
    # When L is not drawn from f0: "uniform" over length_cm, or "population" (D-022: LENGTH_POPULATION, a mixture of
    # adult women, adult men and children from imaging data plus a uniform coverage share; length_cm then unused)
    length_dist: str = "uniform"
    p_high_f0: float = 0.45  # centre f0 log-uniform in high_f0_hz with this probability
    low_f0_hz: tuple[float, float] = (55.0, 400.0)
    high_f0_hz: tuple[float, float] = (300.0, 1300.0)
    f0_limits_hz: tuple[float, float] = (50.0, 1600.0)
    rd: tuple[float, float] = (RD_MIN, RD_MAX)
    rd_wander_sd: tuple[float, float] = (0.0, 0.25)
    loudness_sd_db: tuple[float, float] = (0.0, 3.0)
    jitter: tuple[float, float] = (0.0, 0.02)
    shimmer_db: tuple[float, float] = (0.0, 1.0)
    hnr_db: tuple[float, float] | None = (5.0, 40.0)  # None: no aspiration
    asp_tilt_db_oct: float | None = None  # aspiration tilt before the tract, fixed (no draw); None: +6 dB/oct difference (D-048)
    whisper_tilt_db_oct: float | None = None  # the same for whisper and /h/ onsets (D-063); None: as before
    whisper_level: str = "as-is"  # "as-is": the tilt moves only the whisper's shape, its level matched to the as-is
    # render's broadband power after the tract (D-064); "legacy": the tilt moves the level too (every set before D-064)
    vibrato_rate_hz: tuple[float, float] = (4.0, 8.0)
    vibrato_extent_cents: tuple[float, float] = (40.0, 100.0)  # bulk; see p_vibrato_wide
    p_vibrato_wide: float = 0.3  # extent from (0, 150) instead
    voiced_seg_s: tuple[float, float] = (0.3, 2.0)
    gap_s: tuple[float, float] = (0.05, 0.5)
    gap_kinds: dict = field(default_factory=lambda: {"silence": 0.5, "whisper": 0.25, "frication": 0.25})
    p_whisper_clip: float = 0.06  # whole clip whispered: every voiced segment becomes tract-excited noise
    p_h_onset: float = 0.25  # per voiced segment: /h/-like aspiration (40-120 ms) leading into it
    h_amp: tuple[float, float] = (1.5, 5.0)  # /h/ level, ~5-15 dB below the vowel
    sonorant_includes_whisper: bool = True  # formants are defined on whispered frames too (plan §4; D-012)
    target_every_s: tuple[float, float] = (0.08, 0.4)
    transition_s: tuple[float, float] = (0.03, 0.15)
    p_tube: float = 0.6  # per clip: Story area function + lossy tube (plan §5.1 preferred), else the resonator-cascade prior
    p_tube_constrict: float = 0.15  # per tube target: approximant-like tier II constriction
    # Vowel targets: "box" (tube q1, q2 uniform over Story's box; cascade PB vowels equally likely) or "conversational"
    # (D-022: by conversational vowel frequency around tube targets fitted to PB's men, women and children and
    # interpolated by length, 30 % uniform coverage around their weighted centre; cascade: PB's per-group tables
    # interpolated by length, with schwa, weighted the same way)
    vowel_dist: str = "box"
    # D-249 (opt-in): "close" draws tube targets from tube.CLOSE_VOWELS (close vowels weighted up) around the same
    # PB-fitted centres; the cascade treats it as "box". vowel_jitter is the vowel sampler's jitter (share of the box's
    # width); tube_min_area_cm2 the narrowest substrate area a tube target may have (at Story's size). Defaults reproduce
    # every earlier draw.
    vowel_jitter: float = 0.15
    tube_min_area_cm2: float = 0.1
    p_uniform_formants: float = 0.3
    # Cascade bandwidths: Hawks & Miller's f0 scaling uses the clip's centre f0 (None), or this fixed f0, which keeps
    # tract bandwidths independent of the source (D-020; 132 Hz is where the scaling is 1)
    bandwidth_f0_hz: float | None = None
    # D-065: per-formant bandwidth factor, log-uniform and independent of the formants. bw_factor is the cascade's
    # (plan §5.1's 0.6-1.6); tube_bw_factor multiplies the tube's own bandwidths per formant and target (None: no factor),
    # drawn from a generator of its own, so every other draw stays the clip's
    bw_factor: tuple[float, float] = (0.6, 1.6)
    tube_bw_factor: tuple[float, float] | None = None
    # D-160: with this probability per clip (cascade and tube), each of B1-B4 is redrawn log-uniform between its usual
    # value and wide_bw_caps (Hz; widen only), one position per formant for the whole clip. Training's low-f0 bandwidths
    # are narrow for every formant (D-155, D-156). Own generator, so every other draw stays the clip's; 0 draws nothing
    p_wide_bw: float = 0.0
    wide_bw_caps: tuple[float, float, float, float] = (700.0, 450.0, 650.0, 800.0)
    # D-160: with this probability per clip, LF's return phase Ra is multiplied by a log-uniform factor in ra_factor
    # (Rk and Rg stay on Fant's line; clipped to valid timing, `glottal.ra_scaled`). Own generator; 0 draws nothing
    p_ra_offline: float = 0.0
    ra_factor: tuple[float, float] = (0.5, 3.0)
    # cascade clips with centre f0 in f1_band_f0_hz: per target, F1 = f0 x log-uniform(f1_band_ratio) with this probability
    p_f1_band: float = 0.3
    f1_band_f0_hz: tuple[float, float] = (150.0, 350.0)
    f1_band_ratio: tuple[float, float] = (1.5, 4.5)
    p_cluster: float = 0.1
    p_nasal: float = 0.15
    p_subglottal: float = 0.2
    contour_probs_low: dict = field(default_factory=lambda: {"speech": 0.5, "singing": 0.3, "glide": 0.2})
    contour_probs_high: dict = field(default_factory=lambda: {"singing": 0.7, "glide": 0.2, "speech": 0.1})
    p_register_step: float = 0.15
    p_vibrato: float = 0.8  # in singing contours
    # Hard-case hooks: None, "f1_near_h1", "f1_near_h2" (F1 within 10 % of f0 / 2 f0) or "f2_f3_close" (|F3 - F2| < 300 Hz)
    formant_constraint: str | None = None
    # Glottal coupling within the cycle (D-023), per tube clip: F1-F5 and their bandwidths move towards their
    # open-glottis values as the glottis opens (time-domain voiced path); labels stay the closed-glottis poles.
    # Glottal sizes and the closed-phase gap from Holmberg et al. (1988) and Patel et al. (2026) (`coupling.sample_glottis`).
    p_coupling: float = 0.0
    glottal_peak_area_cm2: tuple[float, float] = (0.05, 0.22)  # at 17.5 cm; scaled by (length / 17.5)^2
    glottal_gap_offset: tuple[float, float] = (-0.3, 0.1)  # closed-phase gap: follows the open quotient, shifted per clip
    # per clip, every shift is multiplied by this: the model's open-glottis shifts are uncertain (D-023: its F2-F3
    # shifts exceed what LPC studies find), and the labels don't depend on them, so the teacher sees the whole range
    coupling_scale: tuple[float, float] = (0.0, 1.0)
    # the lowest this many coupled poles take the model's full shift (scale 1) instead: F1 and B1's are checked against
    # Barney et al. (2007) and Hanson's B1 increases, unlike F2-F3's (D-024, train_v2c2); 0 = all scaled (train_v2c)
    coupling_full_poles: int = 0
    # D-078: on coupled clips, also label "formants_acoustic", each coupled pole at its cycle mean over the frame,
    # F (1 + df <a>), <a> the rendered opening's mean over the frame's 10 ms (the cascade's own trajectory). No draw;
    # False (no such label) reproduces earlier sets. D-079: with it, "glottal_opening", that <a> per frame (NaN on
    # uncoupled clips)
    acoustic_labels: bool = False
    # D-085: on coupled cascade clips, aspiration through the coupled tract (`voice.synthesize`'s coupled_aspiration),
    # not the closed-glottis one, which leaks the closed F1 (D-081). No draw; False reproduces earlier sets
    coupled_aspiration: bool = False
    # Interactive source (D-026), per tube clip: glottal flow from the glottal area and the tract's load
    # (`interactive`), so the tract shapes the source. Replaces the quasi-static coupling on those clips. Labels are
    # the tube's closed-glottis poles, with the area function interpolated through transitions (keyframes at quarter
    # steps) so labels stay exact there; label bandwidths are the tube's own (the glottal losses the speaker's
    # bw_scale stands in for now come from the interaction). Not with formant_constraint (it would move labels
    # off the tube's poles).
    p_interactive: float = 0.0
    interactive_sq: tuple[float, float] = (0.9, 2.0)  # Rosenberg area pulse speed quotient, uniform per clip
    interactive_coupled: bool = True  # False: the same clips with the load's feedback off (the control arm)
    # per interactive clip, the chance the feedback is on (D-026: with it on for every Rosenberg clip, models learnt
    # "Rosenberg source -> read lower" instead of detecting the interaction). 1.0 draws nothing, so earlier sets reproduce
    p_interactive_coupled: float = 1.0
    # per interactive clip, the chance its area pulse is LF-derived (`interactive.lf_area_pulse`, at the clip's Rd)
    # rather than Rosenberg's. Not for training sets: with feedback it counts the interaction twice (D-026; the
    # planned train_v2x was dropped before rendering). 0.0 draws nothing, so earlier sets reproduce
    p_lf_pulse: float = 0.0
    # Rosenberg closure sharpness per interactive clip (`interactive.area_pulse` closure: 1 = Rosenberg, larger =
    # more pressed, flatter source above 1 kHz), log-uniform in this range; None draws nothing (1), so earlier sets
    # reproduce (D-026, train_v2s)
    interactive_closure: tuple[float, float] | None = None
    # D-190: CHIMERA's area pulse (`chimera_source`, as `kl_set`'s since D-189) per interactive clip, drawn in its own
    # generator, tension and breathiness uniform per clip; the tube's aspiration stays. 0.0 draws nothing, so earlier
    # sets reproduce
    p_chimera_pulse: float = 0.0
    chimera_tension: tuple[float, float] = (0.2, 0.8)
    chimera_breathiness: tuple[float, float] = (0.0, 0.5)
    # D-194: on CHIMERA-pulse interactive clips, CHIMERA's glottal turbulence at this gain (`interactive.render`
    # glottal_noise; KL's is `kl_set.KLConfig.chimera_noise_gain`) replaces the tube's aspiration, as in KL (D-189); its
    # seed is the D-190 generator's next draw. None (default): the aspiration stays (D-190), no draw
    interactive_chimera_noise_gain: float | None = None
    # D-195: per non-interactive clip (cascade formants or tube poles), the chance its source is CHIMERA's steady pulse
    # in place of LF's (`source_comb.chimera_cascade_table`: tension and breathiness from chimera_tension and
    # chimera_breathiness, a glottis for the flow law, all drawn in their own generator; per frame at the voice envelope's
    # level); the cascade's jitter, shimmer and aspiration stay, the aspiration's open phase CHIMERA's. 0.0 draws nothing
    p_chimera_cascade: float = 0.0
    # D-196: per non-interactive clip without CHIMERA's source, the chance its source is Rosenberg's area pulse
    # (`source_comb.rosenberg_cascade_frames`: the speed quotient uniform in cascade_sq and a glottis for the flow law,
    # drawn in its own generator [seed, index, 196]). 0.0 draws nothing
    p_rosenberg_cascade: float = 0.0
    cascade_sq: tuple[float, float] = (0.9, 2.0)
    # D-196: with aspiration_model "fitted", Rosenberg- and CHIMERA-source cascade clips take D-199's fits for their source
    # (`ASP_FIT_D196`, timed on the source's own flow, D-200's CHIMERA anchor) instead of the asp_fit_* fields
    asp_fit_source_presets: bool = False
    # D-197: per non-interactive clip, the chance its aspiration is CHIMERA's glottal turbulence without a loop
    # (`turbulence`, `voice.synthesize` turbulence), from a glottis drawn with the noise seed in its own generator; its
    # level is this gain for every clip (calibrated by D-197), not the HNR draw (still made). 0.0 draws nothing
    p_turbulence_aspiration: float = 0.0
    turbulence_aspiration_gain: float = 2.6687809050701922e-05
    # D-198: "classic" (every set so far) or "fitted": on non-interactive clips the aspiration fitted to the turbulence in
    # KL and the tube (`voice._fitted_aspiration`, D-198 amendment 1's combined target, fitted on its reference clips
    # 0-119): its shape, its timing in the cycle and its level law (dB against the voice, 1-5 kHz:
    # a + b log2(f0 / 200) + c log2(L / 17.5) + N(0, sd), the deviation drawn per clip in its own generator)
    aspiration_model: str = "classic"
    # D-199: LF pulses (the interactive tube's and KL's LF-derived area) off Fant's line: per clip and per parameter, with
    # this probability, Ra, Rg or Rk multiplied by a factor log-uniform in its range (D-158's), drawn in its own generator
    # and redrawn where LF's timing breaks at the clip's Rd (`draw_lf_offline`). 0.0 draws nothing
    p_lf_offline: float = 0.0
    lf_offline_ra: tuple[float, float] = (0.5, 3.0)
    lf_offline_rg: tuple[float, float] = (0.8, 1.25)
    lf_offline_rk: tuple[float, float] = (0.7, 1.4)
    # D-199: the interactive tube's turbulence (`interactive_chimera_noise_gain`) on every interactive clip, not only
    # CHIMERA-pulse ones (its noise seed from [seed, index, 199, 1]); False keeps D-194's
    interactive_turbulence_any_pulse: bool = False
    asp_fit_shape: tuple[float, float, float] = (1726.0, 9539.0, -6.0)  # high-pass Hz, low-pass Hz, tilt dB/oct
    asp_fit_timing: tuple[float, float] = (0.21, 1.50)  # floor, exponent
    asp_fit_level: tuple[float, float, float, float] = (-14.12, -10.73, 8.68, 8.05)  # a, b, c, sd
    # D-200: linear terms of the fitted model in the clip's Rd - 1.5 (its median over loud control points) and log2 of
    # its D-160 Ra factor (0 on the line): floor's Rd and Ra slopes, then k's; the level's Rd and Ra slopes (dB). Zero
    # leaves D-198's model as it was; `ASP_FIT_D200` holds D-200's adopted values
    asp_fit_timing_slopes: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    asp_fit_level_slopes: tuple[float, float] = (0.0, 0.0)
    # D-191: the coupled loop's load impedance rolled off from this frequency to zero at Nyquist
    # (`interactive.tract_responses` z_rolloff_hz): without it about half of interactive clips at train_v2's config
    # oscillate at Nyquist (D-191, D-193). None, the default since D-278 (the causal load at 32 kHz needs no roll-off);
    # 7000 (with interactive_load "truncated" and interactive_oversample 1) reproduces sets rendered from D-193 to
    # D-278, None with those D-026's sets; no draw
    interactive_z_rolloff_hz: float | None = None
    # D-192: the coupled loop at this multiple of 16 kHz (`interactive.render` oversample; noise and labels stay at
    # 16 kHz). 2, the default since D-278 with the causal load (D-276/D-277: the speech band converges with the rate,
    # and 32 kHz removes most of the 16 kHz loop's tilt); 1 reproduces earlier sets; no draw
    interactive_oversample: int = 2
    # D-285: where the interactive tube's glottal area is made. "fs" (every set so far): at 16 kHz, upsampled to the loop's
    # rate by `interactive.render`, so the pulse's content above 8 kHz is aliased before the loop. "loop": at
    # interactive_oversample x 16 kHz (`interactive.synthesize` area_rate), the labels its every m-th sample; no draw.
    # Adopted as available by D-286 (D-285's own rules missed it: its measure couldn't see aliasing on harmonics):
    # against a render with the area band-limited to the loop's Nyquist, "loop" has 10-13 dB less aliasing error at
    # 4-7 kHz and harmonic levels closer on 97-99 % of clips. The default since voice-analyser D-293 (Hannah's set
    # decision; no measurable render cost); "fs" reproduces every set rendered before it
    interactive_area_rate: str = "loop"
    # area return phase on interactive clips (`interactive.area_pulse` ret): an exponential approach to closure with
    # LF's Ta at the clip's Rd, so breathy clips get the steep tilt a gradual closure gives (D-026). No draw; False
    # reproduces earlier sets
    interactive_return: bool = False
    # subglottal resonance strength between speakers: the subglottal impedance's magnitude x log-uniform in this range
    interactive_sub_gain: tuple[float, float] = (0.5, 2.0)
    # D-273: the interactive tube's subglottal load. "lumped": three fixed resonances scaled by sub_scale and sub_gain
    # (every set before). "airway": branches.py's trachea and bronchi with yielding walls (`branches.AIRWAY`), sized by
    # the source length and jittered (length, area, wall mass) from a generator of its own ([seed, index, 273]), so the
    # clip's other draws stay; sub_gain is still drawn but unused
    interactive_subglottal: str = "lumped"
    # D-275: how the loop's discrete load is built from the load impedance (`interactive.tract_responses` load):
    # "causal" (from Re Z, passive at Nyquist), the default since D-278; "truncated" reproduces earlier sets. No draw
    interactive_load: str = "causal"
    # D-280: the piriform fossae as two closed side branches of the interactive tube (`tube.Piriform`, literature sizes:
    # `tube.sample_piriform`), drawn from a generator of their own ([seed, index, 280]) so the clip's other draws stay.
    # Labels are then the branched tract's own poles, the branches' poles kept apart (meta tube.piriform). False (the
    # default) reproduces every earlier set
    interactive_piriform: bool = False
    # D-211: the interactive choice and its draws (glottis, speed quotient, subglottal gain, feedback, LF pulse, closure)
    # from a generator of their own ([seed, index, 211, 0]) instead of the clip's, so a clip converted to the interactive
    # tube keeps every other draw (speaker, targets, f0, timing). False: the clip's generator, as every set before
    interactive_own_rng: bool = False
    # D-211: interactive clips' acoustic labels (with acoustic_labels): the tract's poles with the glottis open at the
    # clip's mean voiced glottal area (`coupling.open_poles`, continued from the closed poles; D-203 amendment 2), per
    # keyframe and interpolated as the closed labels are. Feedback clips only (without it acoustic = closed). False:
    # acoustic = closed on every interactive clip, as before. Labels only; the audio is unchanged
    interactive_acoustic_labels: bool = False
    # Area labels (voice-analyser's area pulse register, after D-266): label "area_cycle", per frame, the rendered
    # glottal area (cm^2) over the glottal cycle containing the frame, at this many phases equally spaced from the
    # cycle's start on the clip's glottal phase (`interactive.glottal_area_track`'s cycles; a CHIMERA pulse's own
    # oscillation can sit anywhere in that cycle). NaN on unvoiced frames, frames whose cycle isn't wholly inside the
    # clip, and every non-interactive clip, so mixed sets pack. Labels only: no draw, the audio is unchanged. 0: no label
    area_label_points: int = 0
    # D-211: per clip, the chance the source's anatomy is drawn from a length of its own (uniform in source_length_cm, its
    # own generator [seed, index, 211, 1]) instead of the tract's: the interactive glottis, CHIMERA's body scale and the
    # glottis of CHIMERA's and Rosenberg's cascade sources. 0.0 draws nothing
    p_source_length_indep: float = 0.0
    source_length_cm: tuple[float, float] = (10.0, 20.0)
    # D-051: per tube clip, larynx height and lip protrusion follow sustained trajectories ("sustained": holds of
    # artic_hold_s joined by raised-cosine transitions of artic_transition_s, each level uniform over tube.PG_RANGE /
    # PM_RANGE times the speaker's size, pg and pm independently) instead of a draw per target. None draws nothing,
    # so earlier sets reproduce. The anatomical length stays the clip's; label length_inst_cm follows the tube's length
    articulation: str | None = None
    artic_hold_s: tuple[float, float] = (1.0, 4.0)
    artic_transition_s: tuple[float, float] = (0.2, 1.0)
    # "fixed" (D-050 probe 10): larynx and lip changes held at these values (cm at Story's size, times the speaker's)
    # on every target, with no draws, so clips differing only in them share every other draw
    artic_pg_cm: float = 0.0
    artic_pm_cm: float = 0.0


# How train_v1 and suite_v1 were generated, for fields added since (D-011, D-012). Pinning these
# reproduces those sets exactly; they are also the values to assume when an older index lacks a field.
V1_SETTINGS = {
    "p_tube": 0.0, "p_tube_constrict": 0.15,
    "length_f0_slope_cm": 4.0, "length_f0_sd_cm": 1.0, "length_f0_cap_hz": None, "length_redraw": False,
    "p_f1_band": 0.0, "f1_band_f0_hz": (150.0, 350.0), "f1_band_ratio": (1.5, 4.5),
    "p_whisper_clip": 0.0, "p_h_onset": 0.0, "h_amp": (1.5, 5.0), "sonorant_includes_whisper": False,
    "asp_tilt_db_oct": None,
    "whisper_tilt_db_oct": None,
    "whisper_level": "legacy",  # the sets before D-064 were rendered with the tilt moving the level too
}


# D-022: vocal tract length population (cm). Adults: Story, Vorperian et al. (2018, JASA 143(5)), CT, ages 18-25:
# men 17.6 (SD 0.89), women 15.6 (SD 1.14). Children: Vorperian et al.'s growth curve (same paper, Table I), ages 4-12,
# 11.4-14.5 cm. Groups weighted 45 : 45 : 10 (balanced by sex, so ambiguous frames are not pulled towards either);
# a 20 % coverage share is uniform over 12 cm centred on the groups' weighted mean (16.3 cm).
LENGTH_POPULATION = {
    "groups": (("women", 0.45, "normal", 15.6, 1.14), ("men", 0.45, "normal", 17.6, 0.89), ("children", 0.10, "uniform", 11.4, 14.5)),
    "p_cover": 0.2, "cover_cm": (10.3, 22.3),
}


def _q_draw(cfg, length: float):
    """The tube's (q1, q2) draw for a clip: None (uniform over Story's box), conversational (D-022) or close (D-249)."""
    if cfg.vowel_dist == "conversational":
        return tube.vowel_q_sampler(tube.CONVERSATIONAL_VOWELS, tube.vowel_centres(length), jitter=cfg.vowel_jitter)
    if cfg.vowel_dist == "close":
        return tube.vowel_q_sampler(tube.CLOSE_VOWELS, tube.vowel_centres(length), jitter=cfg.vowel_jitter)
    return None


def _population_length(rng: np.random.Generator) -> tuple[float, str]:
    pop = LENGTH_POPULATION
    lo, hi = pop["cover_cm"]
    if rng.random() < pop["p_cover"]:
        return float(rng.uniform(lo, hi)), "cover"
    w = np.array([g[1] for g in pop["groups"]])
    group, _, kind, a, b = pop["groups"][rng.choice(len(w), p=w / w.sum())]
    if kind == "uniform":
        return float(rng.uniform(a, b)), group
    for _ in range(100):  # redrawn into the coverage range (the tails are far inside it)
        length = rng.normal(a, b)
        if lo <= length <= hi:
            return float(length), group
    return float(np.clip(length, lo, hi)), group


@dataclass
class SynthClip:
    audio: np.ndarray  # float32, FS
    labels: dict[str, np.ndarray]  # per frame
    meta: dict
    components: dict | None = None  # the rendered components before normalisation (generate(keep_components=True))


# ----------------------------------------------------------------------------- helpers


def _choice(rng: np.random.Generator, probs: dict) -> str:
    keys = list(probs)
    p = np.array([probs[k] for k in keys], float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def _loguniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _smooth_noise(rng: np.random.Generator, n: int, corr_pts: float, std: float) -> np.ndarray:
    """Gaussian-smoothed white noise with the given SD (correlation length in control points)."""
    if std == 0 or n == 0:
        return np.zeros(n)
    pad = int(4 * corr_pts) + 1
    w = rng.standard_normal(n + 2 * pad)
    k = np.exp(-0.5 * (np.arange(-pad, pad + 1) / max(corr_pts, 1e-3)) ** 2)
    s = np.convolve(w, k / k.sum(), mode="same")[pad : pad + n]
    return s / (s.std() + 1e-12) * std


def _sustained(rng: np.random.Generator, n: int, lo: float, hi: float, hold_s: tuple[float, float],
               transition_s: tuple[float, float]) -> np.ndarray:
    """D-051: a level held for hold_s, then a raised-cosine move over transition_s to a new level, ...; levels uniform
    in [lo, hi]; n control points (1 ms)."""
    values, times, widths, t = [rng.uniform(lo, hi)], [], [], 0.0
    while True:
        t += rng.uniform(*hold_s) * 1000
        w = rng.uniform(*transition_s) * 1000
        if t >= n:
            break
        times.append(t + w / 2), widths.append(w), values.append(rng.uniform(lo, hi))
        t += w
    return _raised_cosine_steps(n, np.array(times), np.array(values), np.array(widths))


def _raised_cosine_steps(n: int, times: np.ndarray, values: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Piecewise-constant values with raised-cosine transitions centred on `times` (control points)."""
    out = np.full(n, values[0], float)
    idx = np.arange(n)
    for t, v_prev, v, w in zip(times, values[:-1], values[1:], widths):
        x = np.clip((idx - (t - w / 2)) / max(w, 1e-9), 0.0, 1.0)
        out += (v - v_prev) * (0.5 - 0.5 * np.cos(np.pi * x))
    return out


# ----------------------------------------------------------------------------- contours


def _f0_contour(rng, cfg: SynthConfig, n: int, centre: float, kind: str) -> tuple[np.ndarray, dict]:
    """log2 f0 per control point, plus a description."""
    t = np.arange(n) / 1000.0
    base = np.log2(centre)
    info: dict = {"kind": kind, "centre_hz": centre}
    if kind == "flat":
        lf = np.full(n, base)
    elif kind == "speech":
        decl = rng.uniform(-2.0, 0.0) / 12.0  # octaves per second
        wander = _smooth_noise(rng, n, rng.uniform(80, 250), rng.uniform(1.0, 4.0) / 12.0)
        lf = base + decl * (t - t.mean()) + wander
        info.update(declination_st_s=decl * 12)
    elif kind == "glide":
        k = rng.integers(1, 4)
        times = np.sort(rng.uniform(0, n, k))
        vals = base + np.r_[0.0, np.cumsum(rng.uniform(-1.0, 1.0, k))] * rng.uniform(0.2, 1.0)
        lf = _raised_cosine_steps(n, times, vals - vals.mean() + base, rng.uniform(200, 1500, k))
    else:  # singing: notes, portamento, vibrato
        times, vals = [], [base]
        pos = rng.uniform(150, 800)
        while pos < n:
            times.append(pos)
            vals.append(vals[-1] + rng.integers(-7, 8) / 12.0)
            pos += rng.uniform(150, 800)
        vals = np.array(vals)
        vals += base - vals.mean()
        lf = _raised_cosine_steps(n, np.array(times), vals, rng.uniform(30, 150, len(times)))
        if rng.random() < cfg.p_vibrato:
            rate = rng.uniform(*cfg.vibrato_rate_hz) * (1 + _smooth_noise(rng, n, 300, 0.05))
            ext = (rng.uniform(0, 150) if rng.random() < cfg.p_vibrato_wide else rng.uniform(*cfg.vibrato_extent_cents))
            ext_t = ext * (1 + _smooth_noise(rng, n, 400, 0.15))
            onsets = np.r_[0.0, times]
            since = t * 1000 - onsets[np.searchsorted(onsets, t * 1000, side="right") - 1]
            delay = rng.uniform(100, 400)
            ramp = np.clip((since - delay) / 150.0, 0.0, 1.0)
            phase = 2 * np.pi * np.cumsum(rate) / 1000.0 + rng.uniform(0, 2 * np.pi)
            lf = lf + ramp * ext_t / 1200.0 * np.sin(phase)
            info.update(vibrato_rate_hz=float(np.mean(rate)), vibrato_extent_cents=float(ext))
    lo, hi = np.log2(cfg.f0_limits_hz[0]), np.log2(cfg.f0_limits_hz[1])
    return np.clip(lf, lo, hi), info


def _coupled_length(rng, cfg: SynthConfig, centre: float) -> float:
    c = centre if cfg.length_f0_cap_hz is None else min(centre, cfg.length_f0_cap_hz)
    mean = 17.5 - cfg.length_f0_slope_cm * np.log2(c / 110.0)
    if not cfg.length_redraw:  # v1: clip, which piles lengths up at the ends of the range
        return float(np.clip(mean + rng.normal(0, cfg.length_f0_sd_cm), *cfg.length_cm))
    for _ in range(100):
        length = mean + rng.normal(0, cfg.length_f0_sd_cm)
        if cfg.length_cm[0] <= length <= cfg.length_cm[1]:
            return float(length)
    return float(np.clip(length, *cfg.length_cm))


def _constrain(rng, f: np.ndarray, f0: float, how: str, ratio: tuple[float, float] = (1.5, 4.5)) -> np.ndarray:
    """Apply a hard-case formant constraint to one F1..F8 target (then restore ordering)."""
    f = f.copy()
    if how == "f1_band":
        f[0] = f0 * np.exp(rng.uniform(np.log(ratio[0]), np.log(ratio[1])))
    elif how in ("f1_near_h1", "f1_near_h2"):
        f[0] = (1 if how == "f1_near_h1" else 2) * f0 * rng.uniform(0.9, 1.1)
    elif how == "f2_f3_close":
        f[2] = f[1] + rng.uniform(tract.MIN_SPACING_HZ, 300.0)
    else:
        raise ValueError(f"unknown formant constraint {how!r}")
    head = f[:3] if how == "f2_f3_close" else f[:1]
    rest = f[len(head):]
    for i in range(len(rest)):  # keep ascending above the constrained formants
        lower = head[-1] if i == 0 else rest[i - 1]
        if np.isfinite(rest[i]) and rest[i] < lower + tract.MIN_SPACING_HZ:
            rest[i] = lower + tract.MIN_SPACING_HZ
    out = np.r_[head, rest]
    out[out > tract.F_MAX_HZ] = np.nan
    return out


KEYFRAMES_PER_STEP = 4  # interactive tract: keyframes at quarter steps between articulatory targets


def _target_shape(spk: tube.TubeSpeaker, info: dict) -> tube.TubeShape:
    """The tube shape `tube.sample_target` drew (its info) for this speaker."""
    return tube.build_shape(info["q1"], info["q2"], spk.length_cm, pharynx_ratio=spk.pharynx_ratio,
                            area_scale=spk.area_scale, omega_warp=spk.omega_warp, constrict=info.get("constrict"),
                            pg=info["pg_cm"], pm=info["pm_cm"], perimeter_factor=spk.perimeter_factor)


# D-196 stage 2 (amendment 4): D-199's Rosenberg and CHIMERA fits (timed on the source's own flow; terms: Rosenberg's
# Rd - 1.5 and speed quotient - 1.45, CHIMERA's tension - 0.5 and breathiness - 0.25), each level law shifted -7.52 dB to
# D-200's CHIMERA anchor (`reports/analysis/d199/fit.json`). Used by `asp_fit_source_presets`.
ASP_FIT_D196 = {
    "rosenberg": {"asp_fit_shape": (1725.9, 7583.0, -5.5), "asp_fit_timing": (0.0924, 1.568),
                  "asp_fit_timing_slopes": (0.0241, 0.0477, 0.2342, 0.3612),
                  "asp_fit_level": (-16.00, -10.0222, 13.6465, 8.9744), "asp_fit_level_slopes": (10.2004, -3.6305)},
    "chimera": {"asp_fit_shape": (1835.2, 6607.6, -6.0), "asp_fit_timing": (0.068, 1.3678),
                "asp_fit_timing_slopes": (0.0237, 0.1644, 0.3167, 0.3993),
                "asp_fit_level": (-18.78, -11.4668, 3.66, 7.0083), "asp_fit_level_slopes": (-19.6264, 24.5794)},
}


# D-200: the cascade's fitted aspiration as adopted (LF; CHIMERA anchor; `scripts/analysis/d200_aspiration_preset.py`,
# `reports/analysis/d200/preset.json`). Use with `replace(cfg, aspiration_model="fitted", **ASP_FIT_D200)`.
ASP_FIT_D200 = {
    "asp_fit_shape": (1726.0, 6918.0, -5.5),
    "asp_fit_timing": (0.08912, 1.449),
    "asp_fit_timing_slopes": (0.02559, -0.042, 0.2327, -0.137),
    "asp_fit_level": (-12.62, -9.314, 14.43, 9.117),
    "asp_fit_level_slopes": (12.57, 1.581),
}


def draw_lf_offline(cfg: "SynthConfig", seed: int, index: int, rd: np.ndarray) -> tuple[float, float, float] | None:
    """D-199: the clip's (Ra, Rg, Rk) factors off Fant's line, or None at p_lf_offline 0 (no draw). Each parameter
    independently: with probability p_lf_offline a factor log-uniform in its range, else 1. A draw that breaks LF's
    timing at any of the clip's Rd values is redrawn (up to 50 times; then all three on the line)."""
    if cfg.p_lf_offline <= 0:
        return None
    from .glottal import lf_offline_valid

    g = np.random.default_rng([seed, index, 199])
    for _ in range(50):
        f = tuple(float(np.exp(g.uniform(*np.log(r)))) if g.random() < cfg.p_lf_offline else 1.0
                  for r in (cfg.lf_offline_ra, cfg.lf_offline_rg, cfg.lf_offline_rk))
        if lf_offline_valid(rd, *f):
            return f
    return (1.0, 1.0, 1.0)


class _NoLabels(Exception):
    """Raised to skip a label-only pole search (labels False, D-196)."""


def _interactive_tract(spk, drawn, tt, widths, n, glottis, sub_gain, z_rolloff_hz=None, oversample=1, labels=True,
                       kf_out: dict | None = None, sub=None, load="truncated", piriform=None, pir_meta: dict | None = None):
    """Keyframed tract for the interactive source. The articulatory path (the fractional target index per control
    point, with the formants' raised-cosine transitions) is sampled at quarter steps; each keyframe is the area
    function blended between its two targets (`interactive.blend_shapes`), with its own impulse responses and poles.
    Labels interpolate the keyframes' poles in log frequency; the source blends their responses linearly, so the
    two agree to within a quarter step. Returns responses, per-control-point keyframe index and weight, and label
    formants and bandwidths (n, N_POLES) (the tube's own bandwidths). sub (D-273): a `branches.Subglottal` airway as the
    load's subglottal part in place of the lumped resonances. piriform (D-280): a `tube.Piriform` joined to every
    keyframe's tract; labels are then the branched tract's own poles (`tube.piriform_poles`), the branches' poles kept
    out of them, and pir_meta (a dict) gets the targets' branch poles and the pole searches' fallback and failure counts."""
    T = len(drawn)
    shapes = [_target_shape(spk, d[2]) for d in drawn]
    if piriform is not None:
        shapes = [replace(s, piriform=piriform) for s in shapes]
        pir_meta = {} if pir_meta is None else pir_meta
        pir_meta.update(n_keyframes=0, n_refine_fallback=0, n_failed=0, branch_pole_hz=[None] * T)
        tgt: dict = {}

        def target(j):
            if j not in tgt:
                try:
                    tgt[j] = tube.piriform_poles(shapes[j], tract.F_MAX_HZ)
                    pir_meta["branch_pole_hz"][j] = tgt[j][2].tolist()
                except RuntimeError:
                    tgt[j] = None
            return tgt[j]

        def fill(res):
            f, b = np.full(tract.N_POLES, np.nan), np.full(tract.N_POLES, np.nan)
            if res is not None:
                k = min(len(res[0]), tract.N_POLES)
                f[:k], b[:k] = res[0][:k], res[1][:k]
            return f, b
    path = _raised_cosine_steps(n, np.array(tt[1:]), np.arange(T, dtype=float), widths) * KEYFRAMES_PER_STEP
    n_kf = int(np.floor(path.max() + 1e-9)) + 2
    n_kf = min(n_kf, (T - 1) * KEYFRAMES_PER_STEP + 1)
    resp, kf_f, kf_b, kf_sh = [], [], [], []
    for q in range(n_kf):
        j, r = divmod(q, KEYFRAMES_PER_STEP)
        if piriform is not None:  # D-280
            shape = shapes[j] if r == 0 else interactive_source.blend_shapes(shapes[j], shapes[j + 1], r / KEYFRAMES_PER_STEP)
            res = None
            if labels:
                pir_meta["n_keyframes"] += 1
                if r == 0:
                    res = target(j)
                else:
                    ta, tb, wq = target(j), target(j + 1), r / KEYFRAMES_PER_STEP
                    try:
                        if ta is None or tb is None:
                            raise RuntimeError("a target's poles are missing")
                        m = min(len(ta[0]), len(tb[0]))

                        def li(x, y):
                            return np.exp((1 - wq) * np.log(x) + wq * np.log(y))

                        res = tube.refine_piriform(shape, li(ta[0][:m], tb[0][:m]), li(ta[1][:m], tb[1][:m]),
                                                   li(ta[2], tb[2]), li(ta[3], tb[3]), tract.F_MAX_HZ)
                    except RuntimeError:
                        pir_meta["n_refine_fallback"] += 1
                        try:
                            res = tube.piriform_poles(shape, tract.F_MAX_HZ)
                        except RuntimeError:
                            res = None
                if res is None:
                    pir_meta["n_failed"] += 1
            f, b = fill(res)
        elif r == 0:
            shape = shapes[j]
            f, b = drawn[j][0], drawn[j][1] / spk.bw_scale
        else:
            shape = interactive_source.blend_shapes(shapes[j], shapes[j + 1], r / KEYFRAMES_PER_STEP)
            f, b = np.full(tract.N_POLES, np.nan), np.full(tract.N_POLES, np.nan)
            wq = r / KEYFRAMES_PER_STEP
            (fa, ba), (fb, bb) = (drawn[j][0], drawn[j][1] / spk.bw_scale), (drawn[j + 1][0], drawn[j + 1][1] / spk.bw_scale)
            both = np.isfinite(fa) & np.isfinite(fb)
            try:  # Newton from the targets' poles (log-interpolated); the full search if that fails
                if not labels:  # D-196: labels off, so this keyframe's poles stay NaN (labels only; audio unchanged)
                    raise _NoLabels
                pf, pb = tube.refine_poles(shape, np.exp((1 - wq) * np.log(fa[both]) + wq * np.log(fb[both])),
                                           np.exp((1 - wq) * np.log(ba[both]) + wq * np.log(bb[both])))
                keep = pf <= tract.F_MAX_HZ
                f[:keep.sum()], b[:keep.sum()] = pf[keep], pb[keep]
            except _NoLabels:
                pass
            except RuntimeError:
                try:
                    pf, pb = tube.poles(shape, tract.F_MAX_HZ)
                    k = min(len(pf), tract.N_POLES)
                    f[:k], b[:k] = pf[:k], pb[:k]
                except RuntimeError:  # rare: this keyframe's labels stay NaN (masked in the loss)
                    pass
        if oversample > 1:  # D-192: the loop's responses at oversample x FS (same duration and frequency spacing),
            # from one frequency-response computation (the FS grid is the oversampled grid's first part)
            r = interactive_source.tract_responses_oversampled(shape, oversample, FS, sub_scale=glottis.sub_scale,
                                                               sub_gain=sub_gain, z_rolloff_hz=z_rolloff_hz, sub=sub,
                                                               load=load)
        else:
            r = interactive_source.tract_responses(shape, FS, sub_scale=glottis.sub_scale, sub_gain=sub_gain,
                                                   z_rolloff_hz=z_rolloff_hz, sub=sub, load=load)
        resp.append(r)
        kf_sh.append(shape)
        kf_f.append(f)
        kf_b.append(b)
    kf_f, kf_b = np.log(np.array(kf_f)), np.log(np.array(kf_b))
    block = np.minimum(np.floor(path).astype(np.int64), n_kf - 1)
    w = np.where(block < n_kf - 1, path - block, 0.0)
    nxt = np.minimum(block + 1, n_kf - 1)
    formants = np.exp((1 - w)[:, None] * kf_f[block] + w[:, None] * kf_f[nxt])
    bws = np.exp((1 - w)[:, None] * kf_b[block] + w[:, None] * kf_b[nxt])
    if kf_out is not None:  # D-211: the keyframes' shapes and closed poles, for the acoustic labels
        kf_out.update(shapes=kf_sh, kf_f=kf_f, kf_b=kf_b,
                    block=block, w=w, nxt=nxt, target_shapes=shapes)
    return resp, block, w, formants, bws


# ----------------------------------------------------------------------------- clip


@dataclass
class _Voice:
    """The first draws of a clip: its source contour and tract length. `rng` continues the clip's stream after them."""
    rng: np.random.Generator
    n: int
    centre: float
    contour: dict
    rd: np.ndarray
    register_steps: list
    f0: np.ndarray
    length: float
    length_group: str | None
    length_from_f0: bool


def _voice_and_length(index: int, cfg: SynthConfig, seed: int) -> _Voice:
    rng = np.random.default_rng([seed, index])
    dur = rng.uniform(*cfg.duration_s)
    n = int(round(dur * 1000)) + 1  # control points (1 ms)

    # Voice
    high = rng.random() < cfg.p_high_f0
    centre = _loguniform(rng, *(cfg.high_f0_hz if high else cfg.low_f0_hz))
    kind = _choice(rng, cfg.contour_probs_high if centre >= 300 else cfg.contour_probs_low)
    log2f0, contour = _f0_contour(rng, cfg, n, centre, kind)
    rd = np.full(n, rng.uniform(*cfg.rd)) + _smooth_noise(rng, n, 300, rng.uniform(*cfg.rd_wander_sd))
    register_steps = []
    if rng.random() < cfg.p_register_step:
        tstep = int(rng.uniform(0.2, 0.8) * n)
        jump = rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)  # octaves
        width = rng.uniform(5, 40)
        log2f0 = log2f0 + _raised_cosine_steps(n, np.array([tstep]), np.array([0.0, jump]), np.array([width]))
        rd = rd + _raised_cosine_steps(n, np.array([tstep]), np.array([0.0, rng.uniform(-0.6, 0.6)]), np.array([width]))
        register_steps.append({"t_s": tstep / 1000, "octaves": float(jump)})
        log2f0 = np.clip(log2f0, np.log2(cfg.f0_limits_hz[0]), np.log2(cfg.f0_limits_hz[1]))
    rd = np.clip(rd, RD_MIN, RD_MAX)
    f0 = 2.0 ** log2f0

    length_group = None
    from_f0 = bool(rng.random() < cfg.p_length_from_f0)
    if from_f0:
        length = _coupled_length(rng, cfg, centre)
    elif cfg.length_dist == "population":
        length, length_group = _population_length(rng)
    else:
        length = rng.uniform(*cfg.length_cm)
    return _Voice(rng, n, centre, contour, rd, register_steps, f0, float(length), length_group, from_f0)


def _phrasing(rng: np.random.Generator, cfg: SynthConfig, n: int):
    """Phrasing (voiced segments separated by gaps of different kinds), loudness and articulation target times: the
    draws `generate` makes after the source and before the tract kind, none of them rendering."""
    voice_env = np.zeros(n)
    whisper = np.zeros(n)
    fric = np.zeros(n)
    h_env = np.zeros(n)
    segments = []
    whisper_clip = cfg.p_whisper_clip > 0 and rng.random() < cfg.p_whisper_clip
    pos = 0.0 if rng.random() < 0.5 else rng.uniform(*cfg.gap_s) * 1000
    while pos < n:
        seg = rng.uniform(*cfg.voiced_seg_s) * 1000
        a, b = int(pos), int(min(pos + seg, n))
        att, dec = rng.uniform(10, 60), rng.uniform(10, 60)
        idx = np.arange(a, b)
        env = np.minimum(np.clip((idx - a) / att, 0, 1), np.clip((b - idx) / dec, 0, 1))
        target = whisper if whisper_clip else voice_env
        target[a:b] = np.maximum(target[a:b], 0.5 - 0.5 * np.cos(np.pi * env))
        segments.append({"kind": "whispered" if whisper_clip else "voiced", "start_s": a / 1000, "end_s": b / 1000})
        if cfg.p_h_onset > 0 and not whisper_clip and rng.random() < cfg.p_h_onset:
            h0 = max(int(a - rng.uniform(40, 120)), 0)
            if h0 < a:  # rises within 20 ms, holds, then fades out under the vowel's attack
                h1 = min(int(a + att), n)
                hi = np.arange(h0, h1)
                rise = max(min(20.0, (a - h0) / 2), 1.0)
                h_env[h0:h1] = np.maximum(h_env[h0:h1], np.minimum(np.clip((hi - h0) / rise, 0, 1),
                                                                  np.clip((h1 - hi) / max(h1 - a, 1), 0, 1)))
                segments.append({"kind": "h_onset", "start_s": h0 / 1000, "end_s": a / 1000})
        pos = b + rng.uniform(*cfg.gap_s) * 1000
        g0, g1 = b, int(min(pos, n))
        if g1 > g0:
            gk = _choice(rng, cfg.gap_kinds)
            segments.append({"kind": gk, "start_s": g0 / 1000, "end_s": g1 / 1000})
            gi = np.arange(g0, g1)
            genv = np.sin(np.pi * (gi - g0) / max(g1 - g0, 1)) ** 2
            if gk == "whisper":
                whisper[g0:g1] = genv
            elif gk == "frication":
                fric[g0:g1] = genv
    loud = 10 ** (_smooth_noise(rng, n, 300, rng.uniform(*cfg.loudness_sd_db)) / 20)

    # Articulation: targets with cosine transitions in log frequency
    tt, pos = [0.0], 0.0
    while pos < n:
        pos += rng.uniform(*cfg.target_every_s) * 1000
        tt.append(pos)
    return voice_env, whisper, fric, h_env, segments, whisper_clip, loud, tt


def _articulation(rng, cfg: SynthConfig, spk, n: int, tt) -> tuple[list, list]:
    """Per target: imposed larynx and lip changes (cm) under cfg.articulation, else None (sample_target draws them)."""
    if cfg.articulation is None:
        return [None] * len(tt), [None] * len(tt)
    rel = spk.length_cm / tube.STORY_LENGTH_CM
    if cfg.articulation == "fixed":
        return [cfg.artic_pg_cm * rel] * len(tt), [cfg.artic_pm_cm * rel] * len(tt)
    if cfg.articulation != "sustained":
        raise ValueError(f"unknown articulation {cfg.articulation!r}")
    at = np.clip(np.array(tt).astype(int), 0, n - 1)
    pg = _sustained(rng, n, *(np.array(tube.PG_RANGE) * rel), cfg.artic_hold_s, cfg.artic_transition_s)
    pm = _sustained(rng, n, *(np.array(tube.PM_RANGE) * rel), cfg.artic_hold_s, cfg.artic_transition_s)
    return [float(x) for x in pg[at]], [float(x) for x in pm[at]]


def _interactive_rng(seed: int, index: int) -> np.random.Generator:
    """D-211: the generator of a clip's interactive choice and draws (`interactive_own_rng`)."""
    return np.random.default_rng([seed, index, 211, 0])


def _interactive_draw(cfg: SynthConfig, seed: int, index: int) -> bool:
    """D-211: whether a tube clip is interactive under `interactive_own_rng` (the generator's first draw)."""
    return bool(cfg.p_interactive > 0 and cfg.formant_constraint is None
                and _interactive_rng(seed, index).random() < cfg.p_interactive)


def _source_length(cfg: SynthConfig, seed: int, index: int, length: float) -> tuple[float, float | None]:
    """D-211: the length the source's anatomy is drawn at, and the independent draw if one was made (else None)."""
    if cfg.p_source_length_indep > 0:
        g = np.random.default_rng([seed, index, 211, 1])
        if g.random() < cfg.p_source_length_indep:
            ls = float(g.uniform(*cfg.source_length_cm))
            return ls, ls
    return length, None


def clip_length_inst(index: int, cfg: SynthConfig | None = None, seed: int = 0) -> np.ndarray:
    """Clip `index`'s per-frame instantaneous tract length (cm; D-051) without rendering: `generate`'s draws up to the
    transitions, copied in order (tube targets included; a coupled or interactive clip's glottis is drawn but not
    used, since it does not change the target lengths). Equals generate's labels["length_inst_cm"] (tested)."""
    cfg = cfg or SynthConfig()
    if cfg.formant_constraint:
        raise NotImplementedError("formant_constraint draws between the targets and the transitions")
    v = _voice_and_length(index, cfg, seed)
    rng, n, length = v.rng, v.n, v.length
    *_, tt = _phrasing(rng, cfg, n)
    fi = np.arange(0, n - 1, int(round(cfg.hop_s * 1000)))
    use_tube = cfg.p_tube > 0 and rng.random() < cfg.p_tube
    if not use_tube:
        return np.full(len(fi), length)
    spk = tube.sample_speaker(rng, length)
    if cfg.interactive_own_rng:  # D-211: the interactive draws are in their own generator, none in the clip's
        if not _interactive_draw(cfg, seed, index) and cfg.p_coupling > 0 and rng.random() < cfg.p_coupling:
            coupling.sample_glottis(rng, length, cfg.glottal_peak_area_cm2, cfg.glottal_gap_offset)
            rng.uniform(*cfg.coupling_scale)
    elif cfg.p_interactive > 0 and cfg.formant_constraint is None and rng.random() < cfg.p_interactive:
        coupling.sample_glottis(rng, length, cfg.glottal_peak_area_cm2, cfg.glottal_gap_offset)
        rng.uniform(*cfg.interactive_sq)
        rng.uniform(*np.log(cfg.interactive_sub_gain))
        if cfg.interactive_coupled and not cfg.p_interactive_coupled >= 1:
            rng.random()
        if cfg.p_lf_pulse > 0:
            rng.random()
        if cfg.interactive_closure is not None:
            rng.uniform(*np.log(cfg.interactive_closure))
    elif cfg.p_coupling > 0 and rng.random() < cfg.p_coupling:
        coupling.sample_glottis(rng, length, cfg.glottal_peak_area_cm2, cfg.glottal_gap_offset)
        rng.uniform(*cfg.coupling_scale)
    q_draw = _q_draw(cfg, length)
    pg_at, pm_at = _articulation(rng, cfg, spk, n, tt)
    inst = [tube.sample_target(rng, spk, tract.N_POLES, tract.F_MAX_HZ, cfg.p_tube_constrict, q_draw=q_draw,
                               min_area_cm2=cfg.tube_min_area_cm2,
                               pg_cm=pg_at[i], pm_cm=pm_at[i])[2]["length_cm"] for i in range(len(tt))]
    widths = rng.uniform(*cfg.transition_s, len(tt) - 1) * 1000
    return _raised_cosine_steps(n, np.array(tt[1:]), np.array(inst), widths)[fi]


def clip_tract(index: int, cfg: SynthConfig | None = None, seed: int = 0) -> tuple[float, bool, bool]:
    """Clip `index`'s anatomical tract length (cm), whether it was drawn from the clip's f0 (`p_length_from_f0`), and
    whether the clip uses the tube (else the cascade), without rendering: the draws `generate` makes before the tract
    (D-021's VTL labels for sets whose shards are gone)."""
    cfg = cfg or SynthConfig()
    v = _voice_and_length(index, cfg, seed)
    _phrasing(v.rng, cfg, v.n)
    use_tube = cfg.p_tube > 0 and v.rng.random() < cfg.p_tube
    return v.length, v.length_from_f0, bool(use_tube)


def _acoustic_formants(traj: Trajectories, cycles: np.ndarray, coupled: dict, formants: np.ndarray,
                       fi: np.ndarray, bws: np.ndarray | None = None) -> tuple:
    """D-078's acoustic label: each coupled pole at its cycle mean, F (1 + df <a>), <a> the opening (as
    `voice._voiced_coupled` renders it) averaged over the frame's 10 ms; poles above the coupled ones as labelled.
    Also returns <a> per frame (D-079); with `bws`, also the cycle-mean bandwidths B (1 + (bm - 1) <a>) and the
    frame's open quotient (D-081)."""
    from .voice import _open_phase_te, glottal_opening

    te_s = _open_phase_te(traj)
    a = glottal_opening(cycles, te_s, coupling.gap_from_open_quotient(te_s, coupled["gap_offset"]))
    c = np.concatenate([[0.0], np.cumsum(a)])
    lo = np.clip(fi * CTRL - 5 * CTRL, 0, len(a))
    hi = np.clip(fi * CTRL + 5 * CTRL, 0, len(a))
    a_mean = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    out = formants.copy()
    m = min(coupling.N_COUPLED, out.shape[1])
    out[:, :m] *= 1.0 + coupled["df"][fi, :m] * a_mean[:, None]
    if bws is None:
        return out, a_mean
    bout = bws.copy()
    bout[:, :m] *= 1.0 + (coupled["bm"][fi, :m] - 1.0) * a_mean[:, None]
    return out, a_mean, bout, te_s[np.minimum(fi * CTRL, len(te_s) - 1)]


EPI_SECTIONS = 6  # D-203 amendment 1: the epilarynx as the mean area of the sections nearest the glottis


def area_cycles(area: np.ndarray, cycles: np.ndarray, at: np.ndarray, voiced: np.ndarray, k: int) -> np.ndarray:
    """Area labels (`SynthConfig.area_label_points`): for each sample index in `at`, the area over the glottal cycle
    containing it (cycle m: the samples with floor(cycles) == m), at k phases m + j / k, linearly interpolated on the
    phase with the neighbouring cycles' edge samples. (len(at), k) float32; NaN where not voiced or where the cycle
    isn't wholly inside the track."""
    n = min(len(area), len(cycles))
    a, ph = np.asarray(area[:n], float), np.asarray(cycles[:n], float)
    m = np.floor(ph).astype(np.int64)
    out = np.full((len(at), k), np.nan, np.float32)
    if n < 3 or np.any(np.diff(m) < 0):
        return out
    grid = np.arange(k) / k
    for i, s in enumerate(np.asarray(at, np.int64)):
        if not voiced[i] or not 0 <= s < n:
            continue
        lo, hi = np.searchsorted(m, m[s], "left"), np.searchsorted(m, m[s], "right")
        if lo == 0 or hi >= n:
            continue
        out[i] = np.interp(m[s] + grid, ph[lo - 1:hi + 1], a[lo - 1:hi + 1])
    return out


def _interactive_acoustic(kf: dict, area: np.ndarray, voiced: np.ndarray, glottis, fi: np.ndarray) -> dict:
    """D-211: an interactive feedback clip's acoustic formant and bandwidth labels (frames fi), as D-203 amendment 2
    took them: each keyframe's poles with the glottis open at the clip's mean glottal area over its voiced frames
    (`coupling.open_poles`, continued from the keyframe's closed poles; F1-F5 move, higher poles as closed), then
    interpolated between keyframes in log frequency as the closed labels are. A pole whose continuation fails is NaN.
    Also the interaction's strength: the mean area over the epilarynx's (the target shapes' mean of their first
    EPI_SECTIONS sections) and the median acoustic-minus-closed shift in cents per label formant over voiced frames."""
    hop = int(round(FS * 0.01))
    v = np.repeat(voiced, hop)[: len(area)]
    a_mean = float(area[: len(v)][v].mean()) if v.any() else float("nan")
    kf_f, kf_b = kf["kf_f"], kf["kf_b"]  # log, (keyframes, N_POLES)
    af, ab = kf_f.copy(), kf_b.copy()
    n_fail = 0
    for q, shape in enumerate(kf["shapes"]):
        f, b = np.exp(kf_f[q]), np.exp(kf_b[q])
        ok = np.isfinite(f) & np.isfinite(b)
        if not (np.isfinite(a_mean) and a_mean > 0) or ok.sum() == 0:
            af[q, :coupling.N_COUPLED], ab[q, :coupling.N_COUPLED] = np.nan, np.nan
            n_fail += 1
            continue
        fo, bo = coupling.open_poles(shape, a_mean, glottis, f[ok], b[ok])
        m = len(fo)
        with np.errstate(invalid="ignore", divide="ignore"):
            af[q, :m], ab[q, :m] = np.log(fo), np.log(bo)
        n_fail += int(np.any(~np.isfinite(fo[:min(m, N_LABEL_FORMANTS)])))
    block, w, nxt = kf["block"], kf["w"], kf["nxt"]
    F = np.exp((1 - w)[:, None] * af[block] + w[:, None] * af[nxt])[fi, :N_LABEL_FORMANTS]
    B = np.exp((1 - w)[:, None] * ab[block] + w[:, None] * ab[nxt])[fi, :N_LABEL_FORMANTS]
    Fc = np.exp((1 - w)[:, None] * kf_f[block] + w[:, None] * kf_f[nxt])[fi, :N_LABEL_FORMANTS]
    epi = float(np.mean([s.areas[:EPI_SECTIONS].mean() for s in kf["target_shapes"]]))
    with np.errstate(invalid="ignore", divide="ignore"):
        sh = 1200.0 * np.log2(F / Fc)
    shift = [float(np.nanmedian(sh[voiced, k])) if np.isfinite(sh[voiced, k]).any() else float("nan")
             for k in range(N_LABEL_FORMANTS)]
    return {"F": F, "B": B, "area_mean_cm2": a_mean, "epi_area_cm2": epi, "strength": a_mean / epi,
            "shift_cents": shift, "n_keyframes_failed": n_fail}


def _chim_db(chim_c: dict, fi: np.ndarray, k: int) -> np.ndarray:
    """D-195: the frame's CHIMERA comb (dB) as the source label."""
    return 20.0 * np.log10(np.abs(chim_c["coefs"][fi, :k]) + 1e-300)


def generate(index: int, cfg: SynthConfig | None = None, seed: int = 0, keep_components: bool = False,
             labels: bool = True) -> SynthClip:
    """Clip `index` of a set. keep_components: also return the rendered components (voiced, aspiration, whisper,
    frication, total; scale before the clip's normalisation, meta["gain"]) for observability (D-027); no extra draws.
    labels False (D-196): the interactive tube's label-only pole searches are skipped (those formant labels NaN); the
    audio and every draw are unchanged."""
    cfg = cfg or SynthConfig()
    v = _voice_and_length(index, cfg, seed)
    rng, n, centre, contour, rd, register_steps, f0 = v.rng, v.n, v.centre, v.contour, v.rd, v.register_steps, v.f0
    length, length_group = v.length, v.length_group

    voice_env, whisper, fric, h_env, segments, whisper_clip, loud, tt = _phrasing(rng, cfg, n)
    use_tube = cfg.p_tube > 0 and rng.random() < cfg.p_tube  # no draw at p_tube = 0, so cascade-only seeds reproduce
    tube_info, glottis, c_scale = None, None, None
    interactive, area_sq, sub_gain, feedback, closure = False, None, None, None, 1.0
    chimera = None  # D-190
    src_len, src_len_drawn = _source_length(cfg, seed, index, length)  # D-211 (no draw at p_source_length_indep = 0)
    if use_tube:
        spk = tube.sample_speaker(rng, length)
        # no draw at p_interactive = 0 or p_coupling = 0, so earlier sets reproduce
        if cfg.interactive_own_rng:  # D-211: the choice and its draws in their own generator
            gi = _interactive_rng(seed, index)
            is_int = cfg.p_interactive > 0 and cfg.formant_constraint is None and gi.random() < cfg.p_interactive
        else:
            gi = rng
            is_int = cfg.p_interactive > 0 and cfg.formant_constraint is None and rng.random() < cfg.p_interactive
        if is_int:
            interactive = True
            glottis = coupling.sample_glottis(gi, src_len, cfg.glottal_peak_area_cm2, cfg.glottal_gap_offset)
            area_sq = float(gi.uniform(*cfg.interactive_sq))
            sub_gain = float(np.exp(gi.uniform(*np.log(cfg.interactive_sub_gain))))
            feedback = cfg.interactive_coupled and (cfg.p_interactive_coupled >= 1 or gi.random() < cfg.p_interactive_coupled)
            if cfg.p_lf_pulse > 0 and gi.random() < cfg.p_lf_pulse:
                area_sq = None  # LF-derived pulse
            if cfg.interactive_closure is not None:
                closure = float(np.exp(gi.uniform(*np.log(cfg.interactive_closure))))
            if cfg.p_chimera_pulse > 0:  # D-190: own generator, so the clip's other draws stay
                g190 = np.random.default_rng([seed, index, 190])
                if g190.random() < cfg.p_chimera_pulse:
                    from dataclasses import replace as _replace

                    from . import chimera_source
                    from .kl_set import chimera_body_scale

                    tension, breath = float(g190.uniform(*cfg.chimera_tension)), float(g190.uniform(*cfg.chimera_breathiness))
                    chimera = {"src": _replace(chimera_source.ChimeraSource.from_voice(
                        glottis.pressure / chimera_source.CM_H2O, breathiness=breath, tension=tension,
                        body_scale=chimera_body_scale(src_len)), drift=0.0), "seed": int(g190.integers(0, 2**31 - 1)),
                        "meta": {"tension": tension, "breathiness": breath, "body_scale": chimera_body_scale(src_len)}}
                    if cfg.interactive_chimera_noise_gain is not None:  # D-194
                        chimera["noise"] = (float(cfg.interactive_chimera_noise_gain), int(g190.integers(0, 2**31 - 1)))
                        chimera["meta"]["noise_gain"] = float(cfg.interactive_chimera_noise_gain)
        elif cfg.p_coupling > 0 and rng.random() < cfg.p_coupling:
            glottis = coupling.sample_glottis(rng, length, cfg.glottal_peak_area_cm2, cfg.glottal_gap_offset)
            c_scale = float(rng.uniform(*cfg.coupling_scale))
        q_draw = _q_draw(cfg, length)
        pg_at, pm_at = _articulation(rng, cfg, spk, n, tt)
        drawn = [tube.sample_target(rng, spk, tract.N_POLES, tract.F_MAX_HZ, cfg.p_tube_constrict, q_draw=q_draw,
                                    min_area_cm2=cfg.tube_min_area_cm2,
                                    glottis=None if interactive else glottis, pg_cm=pg_at[i], pm_cm=pm_at[i])
                 for i in range(len(tt))]
        targets = np.array([d[0] for d in drawn])
        tube_bws = np.array([d[1] for d in drawn])
        tube_info = {"speaker": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(spk).items()},
                     "targets": [d[2] for d in drawn], "glottis": asdict(glottis) if glottis else None,
                     "coupling_scale": c_scale, "interactive": interactive, "feedback": feedback, "area_sq": area_sq,
                     "pulse": (None if not interactive else "chimera" if chimera else "lf" if area_sq is None else "rosenberg"),
                     **({"chimera": chimera["meta"]} if chimera else {}), "closure": closure,
                     "return": bool(interactive and cfg.interactive_return), "sub_gain": sub_gain}
    else:
        targets = np.array([tract.sample_formants(rng, length, cfg.p_uniform_formants, cfg.p_cluster,
                                                  conversational=cfg.vowel_dist == "conversational") for _ in tt])
        if cfg.p_f1_band > 0 and cfg.f1_band_f0_hz[0] <= centre <= cfg.f1_band_f0_hz[1]:
            f0_at = f0[np.clip(np.array(tt).astype(int), 0, n - 1)]
            targets = np.array([_constrain(rng, t, f, "f1_band", cfg.f1_band_ratio) if rng.random() < cfg.p_f1_band else t
                                for t, f in zip(targets, f0_at)])
    if cfg.formant_constraint:
        f0_at = f0[np.clip(np.array(tt).astype(int), 0, n - 1)]
        targets = np.array([_constrain(rng, t, f, cfg.formant_constraint) for t, f in zip(targets, f0_at)])
    targets = np.log(targets)
    widths = rng.uniform(*cfg.transition_s, len(tt) - 1) * 1000
    logf = np.stack([_raised_cosine_steps(n, np.array(tt[1:]), targets[:, k], widths) for k in range(tract.N_POLES)], 1)
    formants = np.exp(logf)  # NaN poles stay NaN (log(NaN))
    if use_tube:  # the tube's own bandwidths (constraints move only frequencies)
        bw_targets = tube_bws
        if cfg.tube_bw_factor is not None:
            lo, hi = np.log(cfg.tube_bw_factor)
            bw_targets = bw_targets * np.exp(np.random.default_rng([seed, index, 65]).uniform(lo, hi, bw_targets.shape))
    else:
        bw_f0 = centre if cfg.bandwidth_f0_hz is None else cfg.bandwidth_f0_hz
        bw_targets = np.stack([tract.sample_bandwidths(rng, np.exp(targets[i]), bw_f0, cfg.bw_factor) for i in range(len(tt))])
    wide_bw = False
    if cfg.p_wide_bw > 0:  # D-160: own generator, so with it off (or not drawn) the clip is unchanged
        g = np.random.default_rng([seed, index, 160, 1])
        if g.random() < cfg.p_wide_bw:
            wide_bw = True
            pos = g.uniform(size=4)
            bw_targets = bw_targets.copy()
            for k, cap in enumerate(cfg.wide_bw_caps):
                b = bw_targets[:, k]
                widen = np.isfinite(b) & (b < cap)
                bw_targets[widen, k] = np.exp(np.log(b[widen]) + pos[k] * (np.log(cap) - np.log(b[widen])))
    logb = np.stack([_raised_cosine_steps(n, np.array(tt[1:]), np.log(np.nan_to_num(bw_targets[:, k], nan=100.0)), widths)
                     for k in range(tract.N_POLES)], 1)
    bws = np.where(np.isfinite(formants), np.exp(logb), np.nan)
    want_ac = bool(interactive and feedback and labels and cfg.acoustic_labels and cfg.interactive_acoustic_labels)  # D-211
    kf_keep, area_out = ({}, {}) if want_ac else (None, None)
    want_area = bool(interactive and labels and cfg.area_label_points > 0)  # area labels: the rendered area and phase
    if want_area and area_out is None:
        area_out = {}
    d211_meta: dict = {}
    if interactive:
        airway = None
        if cfg.interactive_subglottal == "airway":  # D-273: own generator, so the clip's other draws stay
            from . import branches

            airway = branches.subglottal(src_len, branches.AIRWAY_DX, np.random.default_rng([seed, index, 273]),
                                         branches.AIRWAY)
            tube_info["subglottal"] = {"mode": "airway", "length_cm": float(len(airway.areas) * airway.dx),
                                       "trachea_area_cm2": float(airway.areas[0]), "wall_m": airway.wall_m}
        elif cfg.interactive_subglottal != "lumped":
            raise ValueError(f"interactive_subglottal: {cfg.interactive_subglottal!r} (lumped or airway)")
        piriform, pir_meta = None, None
        if cfg.interactive_piriform:  # D-280: own generator, so the clip's other draws stay
            piriform = tube.sample_piriform(np.random.default_rng([seed, index, 280]), spk.length_cm)
            pir_meta = {}
        kf_shapes, kf_block, kf_w, formants, bws = _interactive_tract(spk, drawn, tt, widths, n, glottis, sub_gain,
                                                                      cfg.interactive_z_rolloff_hz, cfg.interactive_oversample,
                                                                      labels=labels, kf_out=kf_keep, sub=airway,
                                                                      load=cfg.interactive_load, piriform=piriform,
                                                                      pir_meta=pir_meta)
        if piriform is not None:
            tube_info["piriform"] = {"position_cm": float(piriform.position_cm),
                                     "lengths_cm": piriform.lengths.tolist(), "areas_cm2": piriform.areas.tolist(),
                                     "zero_hz": piriform.zeros_hz().tolist(),
                                     "volume_cm3": (piriform.lengths * piriform.areas).tolist(), **pir_meta}
        tube_info["n_keyframes"] = len(kf_shapes)
    extras = tract.sample_extras(rng, length, cfg.p_nasal, cfg.p_subglottal)
    if interactive:  # the load already has the subglottal resonances: keep only the nasal pair (drawn first)
        keep = len(extras["extra_pole_f"]) % 3
        extras = {k: v[:keep] for k, v in extras.items()}
    n_ep, n_ez = len(extras["extra_pole_f"]), len(extras["extra_zero_f"])

    ra_factor = None
    if cfg.p_ra_offline > 0 and not interactive:  # D-160: own generator; the interactive source isn't LF
        g = np.random.default_rng([seed, index, 160, 2])
        if g.random() < cfg.p_ra_offline:
            ra_factor = float(np.exp(g.uniform(*np.log(cfg.ra_factor))))
    chim_c = None  # D-195
    if cfg.p_chimera_cascade > 0 and not interactive:
        g195 = np.random.default_rng([seed, index, 195])
        if g195.random() < cfg.p_chimera_cascade:
            from . import source_comb
            from .kl_set import chimera_body_scale

            tension, breath = float(g195.uniform(*cfg.chimera_tension)), float(g195.uniform(*cfg.chimera_breathiness))
            g_c = coupling.sample_glottis(g195, src_len, cfg.glottal_peak_area_cm2, cfg.glottal_gap_offset)
            table = source_comb.chimera_cascade_table(tension, breath, chimera_body_scale(src_len), g_c)
            va = voice_env * loud
            coefs, te_c = source_comb.chimera_cascade_frames(table, va / va.max() if va.max() > 0 else va)
            chim_c = {"coefs": coefs, "te": te_c,
                      "meta": {"tension": tension, "breathiness": breath, "body_scale": chimera_body_scale(src_len),
                               "glottis": asdict(g_c)}}
    ros_c = None  # D-196
    if cfg.p_rosenberg_cascade > 0 and not interactive and chim_c is None:
        g196 = np.random.default_rng([seed, index, 196])
        if g196.random() < cfg.p_rosenberg_cascade:
            from . import source_comb

            sq_c = float(g196.uniform(*cfg.cascade_sq))
            g_r = coupling.sample_glottis(g196, src_len, cfg.glottal_peak_area_cm2, cfg.glottal_gap_offset)
            coefs, te_r = source_comb.rosenberg_cascade_frames(rd, sq_c, g_r)
            ros_c = {"coefs": coefs, "te": te_r, "meta": {"sq": sq_c, "glottis": asdict(g_r)}}
    src_c = chim_c or ros_c
    traj = Trajectories(
        f0=f0, rd=rd, voice_amp=voice_env * loud,
        whisper_amp=(whisper * loud * rng.uniform(0.3, 1.5)
                     + (h_env * loud * rng.uniform(*cfg.h_amp) if h_env.any() else 0.0)), fric_amp=fric * loud * rng.uniform(0.3, 1.5),
        poles_f=np.concatenate([formants, np.tile(extras["extra_pole_f"], (n, 1))], 1),
        poles_b=np.concatenate([bws, np.tile(extras["extra_pole_b"], (n, 1))], 1),
        zeros_f=np.tile(extras["extra_zero_f"], (n, 1)).reshape(n, n_ez),
        zeros_b=np.tile(extras["extra_zero_b"], (n, 1)).reshape(n, n_ez),
        ra_factor=ra_factor,
        source_coefs=None if src_c is None else src_c["coefs"], source_te=None if src_c is None else src_c["te"],
    )
    coupled = None
    if glottis is not None and not interactive:  # per-target open-glottis shifts, with the same transitions as the formants
        steps = lambda key: np.stack([_raised_cosine_steps(n, np.array(tt[1:]), np.array([d[2][key][j] for d in drawn]), widths)  # noqa: E731
                                      for j in range(coupling.N_COUPLED)], 1)
        sc = c_scale
        if cfg.coupling_full_poles > 0:
            sc = np.full(coupling.N_COUPLED, c_scale)
            sc[:cfg.coupling_full_poles] = 1.0
        coupled = {"df": steps("open_df") * sc, "bm": 1.0 + (steps("open_bm") - 1.0) * sc, "gap_offset": glottis.gap_offset}
    jitter, shimmer = rng.uniform(*cfg.jitter), rng.uniform(*cfg.shimmer_db)
    hnr = None if cfg.hnr_db is None else rng.uniform(*cfg.hnr_db)
    lf_f, g_noise = None, None  # D-199
    if interactive:
        if area_sq is None and not chimera:
            lf_f = draw_lf_offline(cfg, seed, index, rd)
        if (cfg.interactive_turbulence_any_pulse and cfg.interactive_chimera_noise_gain is not None and not chimera):
            g_noise = (float(cfg.interactive_chimera_noise_gain),
                       int(np.random.default_rng([seed, index, 199, 1]).integers(0, 2**31 - 1)))
        comps = interactive_source.synthesize(traj, kf_shapes, kf_block, kf_w, glottis, area_sq, rng, jitter=jitter,
                                              shimmer_db=shimmer, hnr_db=hnr, extras=extras,
                                              coupled=feedback, closure=closure, ret=cfg.interactive_return,
                                              asp_tilt_db_oct=cfg.asp_tilt_db_oct,
                                              whisper_tilt_db_oct=cfg.whisper_tilt_db_oct,
                                              whisper_level=cfg.whisper_level, chimera=chimera,
                                              oversample=cfg.interactive_oversample, glottal_noise=g_noise,
                                              area_rate=cfg.interactive_area_rate,
                                              lf_factors=lf_f, area_out=area_out)
    else:
        turb = None  # D-197
        if cfg.p_turbulence_aspiration > 0:
            g197 = np.random.default_rng([seed, index, 197])
            if g197.random() < cfg.p_turbulence_aspiration:
                g_t = coupling.sample_glottis(g197, length, cfg.glottal_peak_area_cm2, cfg.glottal_gap_offset)
                t_seed = int(g197.integers(0, 2**31 - 1))
                c_src = None
                if chim_c:  # CHIMERA's pulse (D-195): its own glottis and steady source
                    from dataclasses import replace as _replace

                    from .chimera_source import CM_H2O, ChimeraSource

                    m = chim_c["meta"]
                    g_t = coupling.Glottis(**m["glottis"])
                    c_src = _replace(ChimeraSource.from_voice(g_t.pressure / CM_H2O, breathiness=m["breathiness"],
                                                              tension=m["tension"], body_scale=m["body_scale"]), drift=0.0)
                turb = {"gain": float(cfg.turbulence_aspiration_gain), "seed": t_seed, "glottis": g_t, "chimera": c_src}
        fit_asp = None  # D-198
        if cfg.aspiration_model == "fitted":
            g198 = np.random.default_rng([seed, index, 198])
            (hp, lp, tl), (fl, kk), (la, lb, lc, lsd) = cfg.asp_fit_shape, cfg.asp_fit_timing, cfg.asp_fit_level
            fit_asp = {"hp_hz": hp, "lp_hz": lp, "tilt_db_oct": tl, "floor": fl, "k": kk, "a": la, "b": lb, "c": lc,
                       "e": float(g198.normal(0.0, lsd)), "length_cm": float(length)}
            if any(cfg.asp_fit_timing_slopes) or any(cfg.asp_fit_level_slopes):  # D-200
                fit_asp.update(timing_slopes=tuple(cfg.asp_fit_timing_slopes), level_slopes=tuple(cfg.asp_fit_level_slopes),
                               ra_factor=ra_factor)
            if cfg.asp_fit_source_presets and src_c is not None:  # D-196: the source's own fit (D-199, CHIMERA anchor)
                from . import coupling as _cp
                from . import source_comb
                kind = "chimera" if chim_c is not None else "rosenberg"
                P = ASP_FIT_D196[kind]
                g_src = _cp.Glottis(**src_c["meta"]["glottis"])
                if kind == "chimera":
                    m_ = chim_c["meta"]
                    xv = (m_["tension"] - 0.5, m_["breathiness"] - 0.25)
                    gp = source_comb.chimera_flow_period(m_["tension"], m_["breathiness"], m_["body_scale"], g_src)
                else:
                    va_c = voice_env * loud
                    rd_m = float(np.median(rd[va_c > 0.5 * va_c.max()] if va_c.max() > 0 else rd))
                    xv = (rd_m - 1.5, ros_c["meta"]["sq"] - 1.45)
                    gp = source_comb.rosenberg_flow_period(rd_m, ros_c["meta"]["sq"], g_src)
                (hp, lp, tl), (fl, kk), (la, lb, lc, lsd) = P["asp_fit_shape"], P["asp_fit_timing"], P["asp_fit_level"]
                fit_asp = {"hp_hz": hp, "lp_hz": lp, "tilt_db_oct": tl, "floor": fl, "k": kk, "a": la, "b": lb, "c": lc,
                           "e": float(np.random.default_rng([seed, index, 198]).normal(0.0, lsd)), "length_cm": float(length),
                           "x": xv, "g_period": gp, "timing_slopes": P["asp_fit_timing_slopes"],
                           "level_slopes": P["asp_fit_level_slopes"], "source": kind}
        elif cfg.aspiration_model != "classic":
            raise ValueError(f"aspiration_model {cfg.aspiration_model!r}: 'classic' or 'fitted'")
        comps = synthesize(traj, rng, jitter=jitter, shimmer_db=shimmer, hnr_db=hnr, coupling=coupled,
                           asp_tilt_db_oct=cfg.asp_tilt_db_oct, whisper_tilt_db_oct=cfg.whisper_tilt_db_oct,
                           whisper_level=cfg.whisper_level, coupled_aspiration=cfg.coupled_aspiration, turbulence=turb,
                           fitted_aspiration=fit_asp)
    audio = comps["total"]
    peak = np.max(np.abs(audio)) + 1e-12
    gain = 0.5 / peak
    audio = audio * gain

    # Frame labels (frame i at t = i * hop)
    hop_ctrl = int(round(cfg.hop_s * 1000))
    fi = np.arange(0, n - 1, hop_ctrl)
    voiced = voice_env[fi] >= 0.5
    whispered = np.maximum(whisper, h_env)[fi] >= 0.5
    comb40 = None
    if interactive:  # D-190
        from . import source_comb

        if chimera:
            comb = source_comb.chimera_comb(chimera["src"], glottis)
        elif area_sq is None:
            comb = source_comb.lf_area_comb(float(np.mean(rd)), glottis, factors=lf_f)
        else:
            comb = source_comb.rosenberg_comb(float(np.mean(rd)), area_sq, glottis, ret=cfg.interactive_return,
                                              closure=closure)
        comb40 = np.tile(comb.astype(np.float32), (len(fi), 1))
    labels = {
        "t": fi / 1000.0,
        "f0": f0[fi],
        "voiced": voiced,
        "sonorant": voiced | whispered if cfg.sonorant_includes_whisper else voiced,
        "whisper": whispered,
        "formants": formants[fi, :N_LABEL_FORMANTS],
        "bandwidths": bws[fi, :N_LABEL_FORMANTS],
        "rd": np.full(len(fi), np.nan) if chimera or chim_c else rd[fi],  # D-190, D-195: CHIMERA's pulse has no Rd
        # LF harmonics; on interactive clips (D-190) the source's harmonic comb by D-189's rule (`source_comb`: the
        # clip's area pulse through the static flow law, no tract), one comb per clip
        "source_h_db": (comb40[:, :N_SOURCE_HARMONICS] if interactive else _chim_db(chim_c, fi, N_SOURCE_HARMONICS)
                        if chim_c else source_h_db(rd[fi], N_SOURCE_HARMONICS, ra_factor)),
        # D-190: harmonics 1-40 on every clip (LF's table on LF clips: D-161's label_source_h_db40)
        "source_h_db40": (comb40 if interactive else _chim_db(chim_c, fi, 40) if chim_c
                          else source_h_db(rd[fi], 40, ra_factor)),
        "length_cm": np.full(len(fi), length),
        # D-051: the tube's length at each target (anatomical + larynx + lips), with the formants' transitions
        "length_inst_cm": (_raised_cosine_steps(n, np.array(tt[1:]), np.array([d[2]["length_cm"] for d in drawn]), widths)[fi]
                           if use_tube else np.full(len(fi), length)),
    }
    if cfg.area_label_points > 0:  # area labels (see SynthConfig.area_label_points)
        labels["area_cycle"] = (area_cycles(area_out["area"], area_out["cycles"], fi * CTRL, voiced, cfg.area_label_points)
                                if want_area else np.full((len(fi), cfg.area_label_points), np.nan, np.float32))
    if cfg.acoustic_labels:
        if coupled is not None:
            (labels["formants_acoustic"], labels["glottal_opening"], labels["bandwidths_acoustic"],
             labels["open_quotient"]) = _acoustic_formants(traj, comps["cycles"], coupled, labels["formants"], fi,
                                                           labels["bandwidths"])
            m = min(coupling.N_COUPLED, N_LABEL_FORMANTS)  # D-081: the clip's coupling, for oracle checks
            labels["coupling_df"], labels["coupling_bm"] = np.full((len(fi), N_LABEL_FORMANTS), np.nan), np.full((len(fi), N_LABEL_FORMANTS), np.nan)
            labels["coupling_df"][:, :m], labels["coupling_bm"][:, :m] = coupled["df"][fi, :m], coupled["bm"][fi, :m]
            labels["gap_offset"] = np.full(len(fi), coupled["gap_offset"])
        else:
            # D-085: the same keys as a coupled clip, so mixed sets pack (uncoupled: acoustic = closed; the rest unknown)
            labels["formants_acoustic"] = labels["formants"].copy()
            labels["bandwidths_acoustic"] = labels["bandwidths"].copy()
            if want_ac:  # D-211: the interactive tube's acoustic formants at the clip's mean voiced glottal area
                d211 = _interactive_acoustic(kf_keep, area_out["area"], voiced, glottis, fi)
                labels["formants_acoustic"], labels["bandwidths_acoustic"] = d211.pop("F"), d211.pop("B")
                d211_meta.update(d211)
            labels["glottal_opening"] = np.full(len(fi), np.nan)
            labels["open_quotient"] = np.full(len(fi), np.nan)
            labels["coupling_df"] = np.full((len(fi), N_LABEL_FORMANTS), np.nan)
            labels["coupling_bm"] = np.full((len(fi), N_LABEL_FORMANTS), np.nan)
            labels["gap_offset"] = np.full(len(fi), np.nan)
    meta = {
        "index": index, "seed": seed, "fs": FS, "duration_s": len(audio) / FS, "length_cm": length, "length_group": length_group,
        "length_from_f0": v.length_from_f0,
        "contour": contour, "register_steps": register_steps, "segments": segments,
        "jitter": jitter, "shimmer_db": shimmer, "hnr_db": hnr, "gain": gain,
        "tract": "tube" if use_tube else "cascade", "tube": tube_info,
        "extras": {k: v.tolist() for k, v in extras.items()}, "n_extra_poles": n_ep, "n_extra_zeros": n_ez,
        "config": asdict(cfg),
    }
    if cfg.p_wide_bw > 0 or cfg.p_ra_offline > 0:  # D-160 (only when on, so earlier sets' meta is unchanged)
        meta["d160"] = {"wide_bw": wide_bw, "ra_factor": ra_factor}
    if cfg.interactive_own_rng or cfg.interactive_acoustic_labels or cfg.p_source_length_indep > 0:  # D-211 (only when on)
        meta["d211"] = {"source_length_cm": src_len_drawn, **d211_meta}
    if lf_f is not None:  # D-199 (only when drawn)
        meta["lf_offline"] = {"ra": lf_f[0], "rg": lf_f[1], "rk": lf_f[2]}
    if g_noise is not None:
        meta["turbulence_any_pulse"] = {"gain": g_noise[0]}
    if chim_c:  # D-195 (only on such clips)
        meta["chimera_cascade"] = chim_c["meta"]
    if ros_c is not None:  # D-196
        meta["rosenberg_cascade"] = ros_c["meta"]
    if not interactive and fit_asp is not None:  # D-198 (only on such clips)
        meta["fitted_aspiration"] = {"e_db": fit_asp["e"], **({"source": fit_asp["source"]} if "source" in fit_asp else {})}
    if not interactive and turb is not None:  # D-197 (only on such clips)
        meta["turbulence_aspiration"] = {"gain": turb["gain"], "glottis": asdict(turb["glottis"])}
    return SynthClip(audio.astype(np.float32), labels, meta, comps if keep_components else None)
