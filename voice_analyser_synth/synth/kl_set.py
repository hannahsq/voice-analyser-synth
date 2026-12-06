"""Labelled clips through the Kelly-Lochbaum waveguide (`kl.py`) with its subglottal and nasal branches (`branches.py`):
a time-domain reference beside the training synthesisers, for checking a model on physics it was not trained on.

`generate(index, cfg, seed)` has `sampler.generate`'s output (SynthClip: audio, labels, meta; written by
`shards.write_set(..., generator=kl_set.generate)`), and reuses its draws for the voice (f0 contour, Rd, tract length),
phrasing (voiced segments, whisper, frication, loudness, target times), speaker anatomy and articulatory targets
(Story's area functions, `tube.sample_target`). It leaves `sampler.generate` unchanged, so training sets reproduce.

Differences from the interactive tube clips:
- the tract is the waveguide, with the trachea below the glottis (the glottal flow solved with both loads) and a nasal
  branch at the speaker's port; the sampler's pole-zero extras are not used (both are physical here);
- each target is nasalised with chance p_nasal_target, its port opening log-uniform in port_cm2; the opening follows
  the articulation's transitions;
- larynx height and lip protrusion are drawn once per clip (the waveguide's section count is fixed within a clip);
- the source is the interactive source's area pulse (`interactive.glottal_area_track`), with aspiration and whisper
  as flow noise at a rigid glottis through the same waveguide;
- labels are the training definition on the waveguide's own discretised tube (`kl.frame_labels`: `tube.poles`, and
  with the port open the oral roots followed as it opens), at quarter-step keyframes along the articulatory path,
  interpolated in log frequency as `sampler._interactive_tract` does. A formant whose identity is a convention (it
  crossed a nasal pole, `branches.branched_poles`) is NaN in `formants` / `bandwidths` and True in `formants_mixed`.

Nasal murmurs (D-169; p_murmur_target, off by default, drawn from their own generator so a clip without them is
unchanged): a target becomes a murmur with chance p_murmur_target, its place uniform over murmur_places, its shape
`murmur.murmur_shape` (a measured /m n ŋ/ anchor blended toward the previous target's vowel, or the next one's for the
first target, by w uniform up to `murmur.CONTEXT_MAX`), its port log-uniform in murmur_port_cm2. The waveguide then
closes the oral tract (`kl.render(..., closable=True)`) and only the nostrils radiate. Labels on a closed frame:
`formants` NaN and `formants_mixed` True (the oral formants' identities are a convention there), and the murmur's own
labels (`kl.frame_murmurs`, from the nearest quarter-step keyframe): every pole below `kl.LABEL_F_MAX_HZ` with its
bandwidth and oral energy share, the nostril output's zeros with bandwidths, each zero's nearest pole (an index into
`murmur_poles`) and whether it is a clear partner. Every frame also gets `closure`, `port_cm2`, the sinus resonator's
zero `sinus_zero_hz` (NaN with the port closed) and the nasal passage's length `nasal_length_cm` (anatomical: every
frame).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from . import branches, chimera_source, coupling, interactive, kl, murmur, sampler, source_comb, tract, tube
from .noise import aspiration_component, whisper_component
from .sampler import N_LABEL_FORMANTS, N_SOURCE_HARMONICS, SynthClip
from .voice import CTRL, FS, Trajectories


def _base() -> sampler.SynthConfig:
    return replace(sampler.SynthConfig(), p_tube=1.0, hnr_db=(10.0, 35.0))


@dataclass
class KLSetConfig:
    synth: sampler.SynthConfig = field(default_factory=_base)  # voice, phrasing, speaker and target draws
    p_nasal_target: float = 0.25
    port_cm2: tuple[float, float] = (0.05, 1.0)  # log-uniform opening of a nasalised target
    subglottal: bool = True
    sq: tuple[float, float] = (0.9, 2.0)  # Rosenberg speed quotient, uniform per clip
    p_lf_pulse: float = 0.3  # per clip: the LF-derived area pulse instead
    # Rosenberg pulses close with an exponential return in area at LF's Ta for the clip's Rd (`interactive.area_pulse`
    # ret; D-062), instead of the quarter-cosine's corner. No draw; False reproduces earlier sets
    area_return: bool = False
    p_larynx: float = 0.3  # per clip: a larynx height change (tube.PG_RANGE, scaled)
    p_lips: float = 0.3  # per clip: a lip protrusion change (tube.PM_RANGE, scaled)
    oversample: int = kl.OVERSAMPLE
    # D-169: nasal murmur targets (module docstring); 0 leaves every clip as before
    p_murmur_target: float = 0.0
    murmur_places: tuple[str, ...] = murmur.PLACES
    murmur_port_cm2: tuple[float, float] = (0.3, 1.5)  # log-uniform; PROVISIONAL (STH96's sustained nasals: 1.04-1.26)
    # D-189: CHIMERA's area pulse (`chimera_source`) per clip, drawn in its own generator (1, the default since D-189's
    # confirmation; 0 gives the Rosenberg / LF mix of `p_lf_pulse` as before); its tension and breathiness uniform per clip; its glottal turbulence (`kl.render(glottal_noise=...)`)
    # replaces KL's aspiration, at D-188's calibrated gain (CHIMERA's 3.2e-6 raised 18.4 dB)
    p_chimera_pulse: float = 1.0
    chimera_tension: tuple[float, float] = (0.2, 0.8)
    chimera_breathiness: tuple[float, float] = (0.0, 0.5)
    chimera_noise_gain: float = 2.6687809050701922e-05
    # D-199: the glottal turbulence (at chimera_noise_gain) on every clip, not only CHIMERA-pulse ones, replacing KL's
    # aspiration likewise (its noise seed from [seed, index, 199, 1]); False keeps D-189's
    turbulence_any_pulse: bool = False
    # D-196: False gives CHIMERA-pulse clips KL's classic aspiration instead of the turbulence (stage 2's cells); and the
    # pre-D-187 LF area solve (`interactive.lf_area_pulse` legacy), for stage 2's always-in negatives only
    chimera_turbulence: bool = True
    lf_legacy: bool = False

    @property
    def hop_s(self) -> float:
        return self.synth.hop_s


# D-189 (D-188's mapping): CHIMERA's neutral tract length (cm) along its woman-man blend, female weight 0 to 1 in 0.05
# steps (its driver's bodylen mode, CHIMERA 6259e88); body scale 1 - 0.1 w
CHIMERA_BODY_LENGTH_CM = np.array([17.1296, 17.0011, 16.8730, 16.7454, 16.6182, 16.4915, 16.3652, 16.2393, 16.1139, 15.9889,
                                   15.8643, 15.7402, 15.6166, 15.4933, 15.3705, 15.2482, 15.1263, 15.0048, 14.8837, 14.7631,
                                   14.6430])


def chimera_body_scale(length_cm: float) -> float:
    """CHIMERA's body scale for a tract length: the female weight whose neutral length matches (clipped), then 1 - 0.1 w."""
    w = float(np.interp(length_cm, CHIMERA_BODY_LENGTH_CM[::-1], np.linspace(1.0, 0.0, len(CHIMERA_BODY_LENGTH_CM))))
    return 1.0 - 0.1 * w


def _state(p: float, shapes: list, ports: np.ndarray) -> tuple[tube.TubeShape, float]:
    """The tract at fractional target index p: area function blended as the interactive source does, port linear."""
    j = int(min(np.floor(p), len(shapes) - 1))
    w = p - j
    if j >= len(shapes) - 1 or w <= 0.0:
        return shapes[j], float(ports[j])
    return interactive.blend_shapes(shapes[j], shapes[j + 1], w), float((1 - w) * ports[j] + w * ports[j + 1])



N_MURMUR_POLES = 16
N_MURMUR_ZEROS = 4


def _murmur_labels(p_frames: np.ndarray, shapes: list, ports: np.ndarray, kf_mur: list, pk: np.ndarray, os: int,
                   nsect: int, nas: branches.Nasal) -> dict:
    """Per label frame (D-169): closure from the frame's own state, port opening, and the murmur labels of the nearest
    keyframe (a closed frame's bracketing keyframes are both closed: a blend with an open shape is open)."""
    n = len(p_frames)
    states = [_state(p, shapes, ports) for p in p_frames]
    areas = kl._controls([s[0] for s in states], os, nsect, True)[0]
    closure = np.array([branches.closure_section(a) >= 0 for a in areas])
    port = np.array([s[1] for s in states])
    out = {
        "closure": closure, "port_cm2": port,
        "sinus_zero_hz": np.where(port > branches.PORT_CLOSED_CM2, nas.sinus_hz(), np.nan),
        "nasal_length_cm": np.full(n, len(nas.areas) * nas.dx),
        "murmur_poles": np.full((n, N_MURMUR_POLES), np.nan), "murmur_bandwidths": np.full((n, N_MURMUR_POLES), np.nan),
        "murmur_oral_share": np.full((n, N_MURMUR_POLES), np.nan),
        "murmur_zeros": np.full((n, N_MURMUR_ZEROS), np.nan), "murmur_zero_bandwidths": np.full((n, N_MURMUR_ZEROS), np.nan),
        "murmur_zero_partner": np.full((n, N_MURMUR_ZEROS), -1, np.int64),
        "murmur_zero_clear": np.zeros((n, N_MURMUR_ZEROS), bool),
    }
    near = np.minimum(np.round(pk).astype(np.int64), len(kf_mur) - 1)
    for i in np.flatnonzero(closure):
        mu = kf_mur[near[i]]
        if mu is None:  # cannot happen (docstring); left masked if it does
            continue
        k, z = min(len(mu.F), N_MURMUR_POLES), min(len(mu.zeros_F), N_MURMUR_ZEROS)
        out["murmur_poles"][i, :k], out["murmur_bandwidths"][i, :k] = mu.F[:k], mu.B[:k]
        out["murmur_oral_share"][i, :k] = mu.oral_share[:k]
        out["murmur_zeros"][i, :z], out["murmur_zero_bandwidths"][i, :z] = mu.zeros_F[:z], mu.zeros_B[:z]
        out["murmur_zero_partner"][i, :z] = np.where(mu.partner[:z] < k, mu.partner[:z], -1)
        out["murmur_zero_clear"][i, :z] = mu.partner_clear[:z] & (mu.partner[:z] < k)
    return out


def generate(index: int, cfg: KLSetConfig | None = None, seed: int = 0, keep_components: bool = False,
             labels: bool = True) -> SynthClip:
    """Clip `index` of a KL set. labels False (D-196): no pole searches (formant, bandwidth and murmur labels NaN or
    absent); the audio and every draw are unchanged."""
    want_labels = labels
    cfg = cfg or KLSetConfig()
    sc, os = cfg.synth, cfg.oversample
    v = sampler._voice_and_length(index, sc, seed)
    rng, n, f0, rd, length = v.rng, v.n, v.f0, v.rd, v.length
    voice_env, whisper, fric, h_env, segments, _, loud, tt = sampler._phrasing(rng, sc, n)
    T = len(tt)

    spk = tube.sample_speaker(rng, length)
    glottis = coupling.sample_glottis(rng, length, sc.glottal_peak_area_cm2, sc.glottal_gap_offset)
    sq = None if rng.random() < cfg.p_lf_pulse else float(rng.uniform(*cfg.sq))
    rel = length / tube.STORY_LENGTH_CM
    pg = float(rng.uniform(*tube.PG_RANGE) * rel) if rng.random() < cfg.p_larynx else 0.0
    pm = float(rng.uniform(*tube.PM_RANGE) * rel) if rng.random() < cfg.p_lips else 0.0
    q_draw = (tube.vowel_q_sampler(tube.CONVERSATIONAL_VOWELS, tube.vowel_centres(length))
              if sc.vowel_dist == "conversational" else None)
    drawn = [tube.sample_target(rng, spk, tract.N_POLES, tract.F_MAX_HZ, sc.p_tube_constrict, q_draw=q_draw,
                                pg_cm=pg, pm_cm=pm) for _ in range(T)]
    shapes = [sampler._target_shape(spk, d[2]) for d in drawn]
    ports = np.array([float(np.exp(rng.uniform(*np.log(cfg.port_cm2)))) if rng.random() < cfg.p_nasal_target else 0.0
                      for _ in range(T)])
    murmurs = []
    if cfg.p_murmur_target > 0:  # D-169: own generator, so with it off the clip is unchanged
        g = np.random.default_rng([seed, index, 169, 1])
        for t in range(T):
            if g.random() >= cfg.p_murmur_target:
                continue
            place = cfg.murmur_places[int(g.integers(len(cfg.murmur_places)))]
            ctx = t - 1 if t > 0 else min(1, T - 1)
            w = float(g.uniform(0.0, murmur.CONTEXT_MAX[place]))
            port = float(np.exp(g.uniform(*np.log(cfg.murmur_port_cm2))))
            q = (drawn[ctx][2]["q1"], drawn[ctx][2]["q2"])
            shapes[t] = murmur.murmur_shape(place, spk, q, w, pg, pm)
            ports[t] = port
            murmurs.append({"target": t, "place": place, "context_target": ctx, "w": w, "port_cm2": port})
    closable = bool(murmurs)
    dx = kl.section_length(os)
    nas = branches.nasal(length, dx, rng)
    sub = branches.subglottal(length, dx, rng) if cfg.subglottal else None
    port_cm = branches.port_position_cm(shapes[0], rng)
    nsect = kl.n_sections(shapes, os)
    widths = rng.uniform(*sc.transition_s, T - 1) * 1000
    path = sampler._raised_cosine_steps(n, np.array(tt[1:]), np.arange(T, dtype=float), widths)  # per control point

    # labels: quarter-step keyframes along the path, log-interpolated (as sampler._interactive_tract)
    kps = sampler.KEYFRAMES_PER_STEP
    n_kf = min(int(np.floor(path.max() * kps + 1e-9)) + 2, (T - 1) * kps + 1)
    kf_f = np.full((n_kf, tract.N_POLES), np.nan)
    kf_b = np.full((n_kf, tract.N_POLES), np.nan)
    kf_m = np.zeros((n_kf, tract.N_POLES), bool)
    kf_mur: list = [None] * n_kf
    for q in range(n_kf if want_labels else 0):
        shape, port = _state(q / kps, shapes, ports)
        if closable:
            (kf_mur[q],) = kl.frame_murmurs([shape], os, nasal=nas, port_cm=port_cm, port_cm2=port, n_sect=nsect)
            if kf_mur[q] is not None:
                kf_m[q] = True  # no oral formants on a closed frame
                continue
        try:
            (F, B, mixed), = kl.frame_labels([shape], os, nasal=nas, port_cm=port_cm, port_cm2=port, n_sect=nsect)
        except RuntimeError:  # rare: this keyframe's labels stay NaN (masked)
            continue
        k = min(len(F), tract.N_POLES)
        kf_f[q, :k], kf_b[q, :k], kf_m[q, :k] = F[:k], B[:k], mixed[:k]
    hop_ctrl = int(round(sc.hop_s * 1000))
    fi = np.arange(0, n - 1, hop_ctrl)
    pk = path[fi] * kps
    block = np.minimum(np.floor(pk).astype(np.int64), n_kf - 1)
    w = np.where(block < n_kf - 1, pk - block, 0.0)
    nxt = np.minimum(block + 1, n_kf - 1)
    formants = np.exp((1 - w)[:, None] * np.log(kf_f[block]) + w[:, None] * np.log(kf_f[nxt]))
    bws = np.exp((1 - w)[:, None] * np.log(kf_b[block]) + w[:, None] * np.log(kf_b[nxt]))
    mixed = kf_m[block] | (kf_m[nxt] & (w > 0)[:, None])
    formants[mixed], bws[mixed] = np.nan, np.nan

    # source and render
    whisper_amp = whisper * loud * rng.uniform(0.3, 1.5) + (h_env * loud * rng.uniform(*sc.h_amp) if h_env.any() else 0.0)
    traj = Trajectories(f0=f0, rd=rd, voice_amp=voice_env * loud, whisper_amp=whisper_amp,
                        fric_amp=fric * loud * rng.uniform(0.3, 1.5), poles_f=np.zeros((n, 0)), poles_b=np.zeros((n, 0)),
                        zeros_f=np.zeros((n, 0)), zeros_b=np.zeros((n, 0)))
    jitter, shimmer = rng.uniform(*sc.jitter), rng.uniform(*sc.shimmer_db)
    hnr = None if sc.hnr_db is None else rng.uniform(*sc.hnr_db)
    lf_f = sampler.draw_lf_offline(sc, seed, index, rd) if sq is None else None  # D-199: LF off Fant's line
    src = interactive.glottal_area_track(traj, glottis, sq, rng, jitter, shimmer, FS, ret=cfg.area_return, lf_factors=lf_f,
                                          lf_legacy=cfg.lf_legacy)
    g189 = np.random.default_rng([seed, index, 189])  # D-189: its own generator, so the clip's other draws stay
    chim = cfg.p_chimera_pulse > 0 and g189.random() < cfg.p_chimera_pulse
    csrc, noise_seed, chim_meta = None, 0, {}
    if chim:
        from dataclasses import replace as _replace

        from .voice import _per_sample as _ps

        tension, breath = float(g189.uniform(*cfg.chimera_tension)), float(g189.uniform(*cfg.chimera_breathiness))
        chim_meta = {"tension": tension, "breathiness": breath, "body_scale": chimera_body_scale(length)}
        csrc = _replace(chimera_source.ChimeraSource.from_voice(glottis.pressure / chimera_source.CM_H2O, breathiness=breath,
                                                                tension=tension, body_scale=chimera_body_scale(length)), drift=0.0)
        na = len(src["area"])
        va = src["va"][:na]
        van = va / va.max() if va.max() > 0 else va
        area_seed, noise_seed = (int(x) for x in g189.integers(0, 2**31 - 1, 2))
        # D-188 (amendment 1): the voicing gate reads the pressure times the voice envelope; the whole area, its
        # always-open part included, times the envelope (the glottis closes in pauses and whispers); CHIMERA's jitter
        # and shimmer are in its area, so KL's shimmer gain is off
        area = chimera_source.area_track(_ps(traj.f0)[:na], glottis.pressure * van, csrc, float(FS), seed=area_seed)["area"]
        src = {**src, "area": area * van, "shimmer": np.ones_like(src["shimmer"])}
    ns = traj.n_samples
    frames = ns // kl.HOP + 1
    ms = np.minimum(np.arange(frames) * kl.HOP // CTRL, n - 1)
    states = [_state(p, shapes, ports) for p in path[ms]]
    common = dict(oversample=os, subglottal=sub, nasal=nas, port_cm=port_cm, port_cm2=np.array([s[1] for s in states]),
                  n_sect=nsect)
    if closable:
        common["closable"] = True
    frame_shapes = [s[0] for s in states]
    args = (frame_shapes, src["area"], glottis.pressure, glottis.depth_cm, glottis.length_cm)
    # KL audio is d/dt of the radiated volume velocity; / FS gives the interactive source's per-sample difference
    turb_any = cfg.turbulence_any_pulse and not chim  # D-199
    if turb_any:
        noise_seed = int(np.random.default_rng([seed, index, 199, 1]).integers(0, 2**31 - 1))
    chim_turb = chim and cfg.chimera_turbulence  # D-196: CHIMERA's pulse with the classic aspiration when False
    noise = {"glottal_noise": (cfg.chimera_noise_gain, noise_seed)} if chim_turb or turb_any else {}
    out = {"voiced": kl.render(*args, **common, **noise)["audio"][:ns] / FS * src["shimmer"][:ns], "cycles": src["cycles"]}
    va = src["va"][:ns]
    if hnr is not None:
        # the waveguide radiates (d/dt) its flow, so the cascade's source tilt t is a flow tilt of t - 6 dB/oct; None:
        # the first difference of white noise as flow (radiated, about +12 dB/oct: every set before D-062)
        white = rng.standard_normal(ns + 1)
        if chim_turb or turb_any:  # D-189 / D-199: the turbulence (in "voiced") replaces KL's aspiration; the draw above stays
            out["aspiration"] = np.zeros(ns)
        else:
            out["aspiration"] = aspiration_component(
                white, 0.25 + 0.75 * src["pulse"][:ns], va, out["voiced"], tilt_db_oct=sc.asp_tilt_db_oct,
                tract=lambda x: kl.render(*args, flow=x, **common)["audio"][:ns] / FS, hnr_db=hnr, fs=FS,
                offset_db=-6.0)
    from .voice import _per_sample

    wa = _per_sample(traj.whisper_amp)[:ns]
    if wa.any():
        white = rng.standard_normal(ns + 1)
        # as the aspiration's: a flow tilt of t - 6 (the waveguide radiates)
        out["whisper"] = whisper_component(
            white, wa, tilt_db_oct=sc.whisper_tilt_db_oct,
            tract=lambda x: kl.render(*args, flow=x, **common)["audio"][:ns] / FS, fs=FS, offset_db=-6.0,
            level=sc.whisper_level)
    fa = _per_sample(traj.fric_amp)[:ns]
    if fa.any():
        from scipy.signal import butter, sosfilt

        sos = butter(4, rng.uniform(2000, 5000), "highpass", fs=FS, output="sos")
        out["frication"] = sosfilt(sos, rng.standard_normal(ns)) * fa * 0.05
    out["total"] = sum(x for k, x in out.items() if k != "cycles")
    audio = out["total"]
    gain = 0.5 / (np.max(np.abs(audio)) + 1e-12)
    audio = audio * gain

    voiced = voice_env[fi] >= 0.5
    # D-189: the source's harmonic comb, by one rule for every pulse (`source_comb`: one nominal period of the clip's
    # area through the static flow law at its pressure, no tract), one comb per clip
    if chim:
        comb = source_comb.chimera_comb(csrc, glottis)
    elif sq is None:
        comb = source_comb.lf_area_comb(float(np.mean(rd)), glottis, factors=lf_f)
    else:
        comb = source_comb.rosenberg_comb(float(np.mean(rd)), sq, glottis, ret=cfg.area_return)
    comb40 = np.tile(comb.astype(np.float32), (len(fi), 1))
    whispered = np.maximum(whisper, h_env)[fi] >= 0.5
    labels = {
        "t": fi / 1000.0,
        "f0": f0[fi],
        "voiced": voiced,
        "sonorant": voiced | whispered if sc.sonorant_includes_whisper else voiced,
        "whisper": whispered,
        "formants": formants[:, :N_LABEL_FORMANTS],
        "bandwidths": bws[:, :N_LABEL_FORMANTS],
        "rd": np.full(len(fi), np.nan) if chim else rd[fi],  # D-189: CHIMERA's pulse has no Rd
        "source_h_db": comb40[:, :N_SOURCE_HARMONICS],
        "source_h_db40": comb40,
        "length_cm": np.full(len(fi), length),
        "length_inst_cm": np.full(len(fi), nsect * dx),  # the waveguide's tube, fixed within the clip
        "formants_mixed": mixed[:, :N_LABEL_FORMANTS],
    }
    if closable and want_labels:
        labels.update(_murmur_labels(path[fi], shapes, ports, kf_mur, pk, os, nsect, nas))
    meta = {
        "index": index, "seed": seed, "fs": FS, "duration_s": len(audio) / FS, "length_cm": length,
        "length_group": v.length_group, "length_from_f0": v.length_from_f0, "contour": v.contour,
        "register_steps": v.register_steps, "segments": segments, "jitter": jitter, "shimmer_db": shimmer,
        "hnr_db": hnr, "gain": gain, "tract": "kl",
        "kl": {"speaker": {k: (x.tolist() if isinstance(x, np.ndarray) else x) for k, x in asdict(spk).items()},
               "targets": [d[2] for d in drawn], "glottis": asdict(glottis), "pulse": "chimera" if chim else ("lf" if sq is None else "rosenberg"),
               **({"lf_offline": {"ra": lf_f[0], "rg": lf_f[1], "rk": lf_f[2]}} if lf_f else {}),
               **({"turbulence_any_pulse": True} if turb_any else {}),
               **({"chimera_turbulence": False} if chim and not chim_turb else {}),
               **({"lf_legacy": True} if cfg.lf_legacy and sq is None and not chim else {}),
               **({"chimera": chim_meta} if chim else {}), "area_return": bool(cfg.area_return and sq is not None),
               "area_sq": sq, "pg_cm": pg, "pm_cm": pm, "n_sections": nsect, "oversample": os,
               "port_cm": port_cm, "port_cm2_targets": ports.tolist(), **({"murmurs": murmurs} if murmurs else {}),
               "nasal": {k: (x.tolist() if isinstance(x, np.ndarray) else x) for k, x in asdict(nas).items()},
               "subglottal": None if sub is None else {k: (x.tolist() if isinstance(x, np.ndarray) else x)
                                                       for k, x in asdict(sub).items()}},
        "config": asdict(cfg),
    }
    return SynthClip(audio.astype(np.float32), labels, meta, out if keep_components else None)
