"""A self-oscillating body-cover glottis in the KL waveguide (D-180; opt-in, nothing else uses it).

The folds: Story & Titze (1995)'s three-mass model (JASA 97(2), 1249-1260, doi:10.1121/1.412234): Eqs. 1-11 for the
motion and collisions, Eqs. 17 and 19-23 for the glottal pressures. Its constants from muscle activation (a_CT, a_TA,
a_LC): Titze & Story (2002)'s rules (JASA 112(3), 1064-1076, doi:10.1121/1.1496080; Eqs. 43-63 and Table I, male
constants, damping ratios 0.1 / 0.6 / 0.1). The mucosa's eps2 is -0.35, not the table's +0.35: that reproduces the
paper's own Fig. 7 (D-180 amendment 3). cgs units throughout.

Coupling (`render`): each sample the glottal area is the smaller of the folds' two openings; KL's own flow law solves the
flow against the arriving waves (as `kl._run` does for a prescribed area); the pressure just below the glottis (the
trachea's waves) and just above it (the first section's) then drive the folds, stepped by semi-implicit Euler at
KL's internal rate. `kl._run` is not touched, so nothing that renders KL today changes.

D-184 additions (both off by default, so D-180 to D-183 render as before):
- Galindo et al. (2017)'s triangular glottis (JSLHR 60, 2452-2471, doi:10.1044/2017_JSLHR-S-16-0412; A17-A34):
  `pgd_cm`, the posterior glottal distance. Each fold's edge is displaced by PGD/2 * z/L (z = 0 anteriorly); the folds
  are computed as `n_strips` independent strips along z (pressures per strip by Story & Titze's rule, forces summed,
  collision per strip, collision damping scaled by the closed fraction). A fixed posterior opening
  PGO = gamma La cos th (PGD - gamma La sin th), PGD = 2 La sin th (arytenoid displacement 0; La 1.751 cm, gamma 0.2),
  is added to the area in the flow law.
- Their turbulent noise (Eq. 1-2): U_n = N_f (Re^2 - Re_c^2) for Re > 1200, added to the glottal flow each sample.
  `noise` is N_f per internal sample (cm^3/s), made by `galindo_noise`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.signal import resample_poly

from . import kl
from .interactive import KT
from .tube import C_CM_S, MU, RHO, WALL_B, WALL_K, WALL_M

# Titze & Story (2002), male
L0, T0 = 1.6, 0.30  # cm
D_MUC, D_LIG, D_MUS = 0.2, 0.2, 0.4  # cm
G_EL, R_EL, H_EL = 0.2, 3.0, 0.2  # elongation rule
RHO_T = 1.04  # g/cm^3
MU_C, MU_B = 5000.0, 10000.0  # dyn/cm^2 (500 Pa, 1000 Pa)
KPA = 1.0e4  # dyn/cm^2
PASSIVE = {"muc": (-0.5, -0.35, 0.5, 30.0, 4.4), "lig": (-0.5, -0.00, 0.4, 1.393, 17.0), "mus": (-0.5, -0.05, 1.0, 1.50, 6.5)}
SIGMA_M, EPS_M, B_ACT = 105.0, 0.4, 1.07
ZETA = (0.1, 0.6, 0.1)  # lower, upper, body
ZETA_COL = 0.4  # added to a cover mass in collision (Story & Titze 1995)
ETA = 100.0  # cm^-2
ETA_COL, H_COL = 500.0, 3.0
LA_CM, GAMMA_A = 1.751, 0.2  # Galindo et al. (2017): arytenoid face, its open portion
RE_C = 1200.0
NOISE_BOUND = 2.0e-6  # Galindo et al.'s bound, read as cm^3/s (D-184)
NOISE_FS = 44100.0  # Alzamendi et al. (2022)'s rate, inferred for Galindo et al. (D-184)


def passive(eps: float, layer: str) -> float:
    """Titze & Story (2002) Eq. 54, dyn/cm^2."""
    e1, e2, s0, s2, c = PASSIVE[layer]
    if eps < e1:
        return 0.0
    s = -(s0 / e1) * (eps - e1)
    if eps > e2:
        s += s2 * (np.exp(c * (eps - e2)) - c * (eps - e2) - 1.0)
    return s * KPA


@dataclass
class Folds:
    a_ct: float
    a_ta: float
    a_lc: float
    eps: float
    L: float
    T: float
    zn: float
    Db: float
    Dc: float
    xi01: float
    xi02: float
    m1: float
    m2: float
    M: float
    k1: float
    k2: float
    kc: float
    K: float

    def params(self) -> np.ndarray:
        """The kernel's parameter vector."""
        d = [2 * ZETA[0] * np.sqrt(self.m1 * self.k1), 2 * ZETA[1] * np.sqrt(self.m2 * self.k2), 2 * ZETA[2] * np.sqrt(self.M * self.K)]
        dc = [2 * ZETA_COL * np.sqrt(self.m1 * self.k1), 2 * ZETA_COL * np.sqrt(self.m2 * self.k2)]
        return np.array([self.L, self.T, self.zn, self.xi01, self.xi02, self.m1, self.m2, self.M, self.k1, self.k2,
                         self.kc, self.K, *d, *dc], float)


def rules(a_ct: float, a_ta: float, a_lc: float) -> Folds:
    """Titze & Story (2002) Eqs. 43-63, three-mass version."""
    eps = G_EL * (R_EL * a_ct - a_ta) - H_EL * a_lc
    L = L0 * (1.0 + eps)
    T = T0 / (1.0 + 0.8 * eps)
    zn = (1.0 + a_ta) * T / 3.0
    Db = (a_ta * D_MUS + 0.5 * D_LIG) / (1.0 + 0.2 * eps)
    Dc = (D_MUC + 0.5 * D_LIG) / (1.0 + 0.2 * eps)
    xi02 = 0.25 * L0 * (1.0 - 2.0 * a_lc)
    xi01 = xi02 + T * (0.05 - 0.15 * a_ta)
    s_lig = passive(eps, "lig")
    s_mus = a_ta * SIGMA_M * KPA * max(0.0, 1.0 - B_ACT * (eps - EPS_M) ** 2) + passive(eps, "mus")
    s_b = (0.5 * s_lig * D_LIG + s_mus * D_MUS) / Db
    s_c = (passive(eps, "muc") * D_MUC + 0.5 * s_lig * D_LIG) / Dc
    r = zn / T
    k1 = 2 * MU_C * (L * T / Dc) * r + np.pi**2 * s_c * (Dc / L) * zn
    k2 = 2 * MU_C * (L * T / Dc) * (1 - r) + np.pi**2 * s_c * (Dc / L) * T * (1 - r)
    kc = (0.5 * MU_C * (L * Dc / T) / (1 / 3 - r * (1 - r)) - 2 * MU_C * (L * T / Dc)) * r * (1 - r)
    K = 2 * MU_B * L * T / Db + np.pi**2 * s_b * (Db / L) * T
    return Folds(a_ct, a_ta, a_lc, eps, L, T, zn, Db, Dc, xi01, xi02, RHO_T * L * T * Dc * r, RHO_T * L * T * Dc * (1 - r),
                 RHO_T * L * T * Db, k1, k2, kc, K)


@njit(cache=True)
def _areas(p, x1, x2):
    return 2.0 * p[0] * max(p[3] + x1, 0.0), 2.0 * p[0] * max(p[4] + x2, 0.0)


def pgo_cm2(pgd_cm: float) -> float:
    """Galindo et al. (2017) A31-A32 with no arytenoid displacement."""
    if pgd_cm <= 0.0:
        return 0.0
    th = np.arcsin(pgd_cm / (2.0 * LA_CM))
    return float(GAMMA_A * LA_CM * np.cos(th) * (pgd_cm - GAMMA_A * LA_CM * np.sin(th)))


def galindo_noise(n_internal: int, fs_internal: float, seed: int, bound: float = NOISE_BOUND) -> np.ndarray:
    """N_f: uniform in +-bound, drawn at 44.1 kHz, band-passed 300-3000 Hz (a second-order Butterworth band-pass), then
    interpolated to the internal rate."""
    from fractions import Fraction

    from scipy.signal import butter, sosfilt

    fr = Fraction(int(fs_internal), int(NOISE_FS))
    n_lo = int(np.ceil(n_internal * NOISE_FS / fs_internal)) + 64
    x = np.random.default_rng(seed).uniform(-bound, bound, n_lo)
    x = sosfilt(butter(1, [300.0, 3000.0], "bandpass", fs=NOISE_FS, output="sos"), x)
    return resample_poly(x, fr.numerator, fr.denominator)[:n_internal]


@njit(cache=True)
def _tri_areas(p, x1, x2, pgd, ns):
    """Summed strip openings (lower, upper), the glottal area (sum of the strips' smaller openings) and the open length."""
    L = p[0]
    dz = L / ns
    s1, s2, g, lo = 0.0, 0.0, 0.0, 0.0
    for j in range(ns):
        d = 0.5 * pgd * (j + 0.5) / ns
        b1 = 2.0 * dz * max(p[3] + x1 + d, 0.0)
        b2 = 2.0 * dz * max(p[4] + x2 + d, 0.0)
        s1 += b1
        s2 += b2
        m = min(b1, b2)
        g += m
        if m > 0.0:
            lo += dz
    return s1, s2, g, lo


@njit(cache=True)
def _fold_step_tri(p, s, ps, pi, dt, pgd, ns):
    """`_fold_step` with Galindo et al.'s triangular glottis: ns strips along the fold, each with its own pressures and
    collision; equal to `_fold_step` at pgd 0."""
    L, T, zn, xi01, xi02, m1, m2, M, k1, k2, kc, K, d1, d2, db, dc1, dc2 = (
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15], p[16])
    x1, x2, xb, v1, v2, vb = s[0], s[1], s[2], s[3], s[4], s[5]
    dz = L / ns
    fe1, fe2, fc1, fc2, cl1, cl2 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for j in range(ns):
        d = 0.5 * pgd * (j + 0.5) / ns
        c1, c2 = xi01 + x1 + d, xi02 + x2 + d
        a1, a2 = max(c1, 0.0), max(c2, 0.0)
        if a1 <= 0.0 and a2 <= 0.0:
            p1, p2 = 0.0, 0.0
        elif a1 <= 0.0:
            p1, p2 = 0.0, pi
        elif a2 <= 0.0:
            p1, p2 = ps, 0.0
        elif a2 < a1:
            p1, p2 = ps - (ps - pi) * (a2 / a1) ** 2, pi
        else:
            p1, p2 = pi, pi
        fe1 += p1 * dz * zn
        fe2 += p2 * dz * (T - zn)
        if c1 < 0.0:
            fc1 += -H_COL * k1 * (c1 + ETA_COL * c1 * c1 * c1) * (dz / L)
            cl1 += 1.0
        if c2 < 0.0:
            fc2 += -H_COL * k2 * (c2 + ETA_COL * c2 * c2 * c2) * (dz / L)
            cl2 += 1.0
    y1, y2 = x1 - xb, x2 - xb
    fk1 = -k1 * (y1 + ETA * y1 * y1 * y1)
    fk2 = -k2 * (y2 + ETA * y2 * y2 * y2)
    fkb = -K * (xb + ETA * xb * xb * xb)
    fkc = -kc * (x1 - x2)
    e1 = d1 + dc1 * cl1 / ns
    e2 = d2 + dc2 * cl2 / ns
    fd1, fd2, fdb = -e1 * (v1 - vb), -e2 * (v2 - vb), -db * vb
    s[3] = v1 + dt * (fk1 + fd1 + fkc + fe1 + fc1) / m1
    s[4] = v2 + dt * (fk2 + fd2 - fkc + fe2 + fc2) / m2
    s[5] = vb + dt * (fkb + fdb - (fk1 + fd1 + fk2 + fd2)) / M
    s[0] = x1 + dt * s[3]
    s[1] = x2 + dt * s[4]
    s[2] = xb + dt * s[5]


@njit(cache=True)
def _fold_step(p, s, ps, pi, dt):
    """One semi-implicit Euler step of the three masses. s: (x1, x2, xb, v1, v2, vb), changed in place."""
    L, T, zn, xi01, xi02, m1, m2, M, k1, k2, kc, K, d1, d2, db, dc1, dc2 = (
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15], p[16])
    x1, x2, xb, v1, v2, vb = s[0], s[1], s[2], s[3], s[4], s[5]
    a1, a2 = _areas(p, x1, x2)
    if a1 <= 0.0 and a2 <= 0.0:
        p1, p2 = 0.0, 0.0
    elif a1 <= 0.0:
        p1, p2 = 0.0, pi
    elif a2 <= 0.0:
        p1, p2 = ps, 0.0
    elif a2 < a1:
        p1, p2 = ps - (ps - pi) * (a2 / a1) ** 2, pi
    else:
        p1, p2 = pi, pi
    fe1, fe2 = p1 * L * zn, p2 * L * (T - zn)
    y1, y2 = x1 - xb, x2 - xb
    fk1 = -k1 * (y1 + ETA * y1 * y1 * y1)
    fk2 = -k2 * (y2 + ETA * y2 * y2 * y2)
    fkb = -K * (xb + ETA * xb * xb * xb)
    fkc = -kc * (x1 - x2)
    c1, c2 = xi01 + x1, xi02 + x2
    e1 = d1 + (dc1 if c1 < 0.0 else 0.0)
    e2 = d2 + (dc2 if c2 < 0.0 else 0.0)
    fd1, fd2, fdb = -e1 * (v1 - vb), -e2 * (v2 - vb), -db * vb
    fc1 = -H_COL * k1 * (c1 + ETA_COL * c1 * c1 * c1) if c1 < 0.0 else 0.0
    fc2 = -H_COL * k2 * (c2 + ETA_COL * c2 * c2 * c2) if c2 < 0.0 else 0.0
    s[3] = v1 + dt * (fk1 + fd1 + fkc + fe1 + fc1) / m1
    s[4] = v2 + dt * (fk2 + fd2 - fkc + fe2 + fc2) / m2
    s[5] = vb + dt * (fkb + fdb - (fk1 + fd1 + fk2 + fd2)) / M
    s[0] = x1 + dt * s[3]
    s[1] = x2 + dt * s[4]
    s[2] = xb + dt * s[5]


@njit(cache=True)
def _run_bc(areas, loss_g, loss_z, loss_p, lip, step, fp, ag_fixed, p_lung, kv, wall, dt, dx,
            sg_areas, sg_g, sg_z, lung, nj, n_areas, n_g, n_z, n_lip, helm, gap, noise):
    """`kl._run` (coupled, not impulse) with the glottal area from the folds (fp: `Folds.params`), or, if ag_fixed is
    non-empty, prescribed per internal sample (the same waveguide with a kinematic source). p_lung per internal
    sample. gap: (pgd, pgo, n_strips); n_strips 0 is D-180's rectangular glottis. noise: N_f per sample, or empty.
    Returns (lip, glottal, nostril volume velocity, glottal area, P_s, P_i, the noise flow U_n) per sample."""
    n_ctrl, N = areas.shape
    M = len(p_lung)
    K = len(loss_p)
    rc = RHO * C_CM_S
    fw, bw, nf, nb = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    sx, sy = np.zeros((2, N, K)), np.zeros((2, N, K))
    wx, wv = np.zeros(N - 1), np.zeros(N - 1)
    a = np.empty(N)
    lf_x1, lf_y1 = 0.0, 0.0
    Ns = len(sg_areas)
    has_sg = Ns > 0
    Ns1 = max(Ns, 1)
    tf, tb, ntf, ntb = np.zeros(Ns1), np.zeros(Ns1), np.zeros(Ns1), np.zeros(Ns1)
    tsx, tsy = np.zeros((2, Ns1, K)), np.zeros((2, Ns1, K))
    lung_lp = 0.0
    has_n = nj >= 0
    Nn = n_areas.shape[1]
    gf, gb, ngf, ngb = np.zeros(Nn), np.zeros(Nn), np.zeros(Nn), np.zeros(Nn)
    gsx, gsy = np.zeros((2, Nn, K)), np.zeros((2, Nn, K))
    an = np.empty(Nn)
    nl_x1, nl_y1 = 0.0, 0.0
    h_at, h_m, h_r, h_cinv = int(helm[0]), helm[1], helm[2], helm[3]
    hu, hq = 0.0, 0.0
    u_lip, u_g, u_nose = np.zeros(M), np.zeros(M), np.zeros(M)
    ag_out, ps_out, pi_out = np.zeros(M), np.zeros(M), np.zeros(M)
    un_out = np.zeros(M)
    wm, wb, wk, use_wall = wall[0], wall[1], wall[2], wall[3] > 0.0
    fixed = len(ag_fixed) > 0
    st = np.zeros(6)
    pgd, pgo, ns = gap[0], gap[1], int(gap[2])
    has_noise = len(noise) > 0
    nu = MU / RHO
    for t in range(M):
        c = t // step
        if c >= n_ctrl - 1:
            c, w = n_ctrl - 1, 0.0
        else:
            w = (t - c * step) / step
        for i in range(N):
            a[i] = areas[c, i] if w == 0.0 else (1.0 - w) * areas[c, i] + w * areas[c + 1, i]
        if has_n:
            for k in range(Nn):
                an[k] = n_areas[c, k] if w == 0.0 else (1.0 - w) * n_areas[c, k] + w * n_areas[c + 1, k]
        b0, b1, a1 = lip[c, 0], lip[c, 1], lip[c, 2]
        p_sub = p_lung[t]
        p_in = bw[0]
        a_t = tb[0]
        zt = rc / sg_areas[0] if has_sg else 0.0
        lo = 0.0
        if fixed:
            g = ag_fixed[t]
            lo = fp[0] if g > 0.0 else 0.0
        elif ns > 0:
            _, _, g, lo = _tri_areas(fp, st[0], st[1], pgd, ns)
            g += pgo
        else:
            g1, g2 = _areas(fp, st[0], st[1])
            g = min(g1, g2)
            lo = fp[0] if g > 0.0 else 0.0
        rhs = 2.0 * a_t - 2.0 * p_in if has_sg else p_sub - 2.0 * p_in
        ug = 0.0
        if g > 1e-9 and rhs != 0.0:
            qa = KT * RHO / 2.0 / (g * g)
            qb = kv / (g * g * g) + rc / a[0] + zt
            r = abs(rhs)
            ug = 2.0 * r / (qb + np.sqrt(qb * qb + 4.0 * qa * r))
            if rhs < 0.0:
                ug = -ug
        if has_noise and g > 1e-9:
            per = 2.0 * lo + (2.0 * GAMMA_A * LA_CM if pgo > 0.0 else 0.0)
            if per > 0.0:
                re = abs(ug) * (4.0 * g / per) / (g * nu)
                if re > RE_C:
                    un = noise[t] * (re * re - RE_C * RE_C)
                    ug += un
                    un_out[t] = un
        u_g[t] = ug
        ag_out[t] = g
        p_above = rc * ug / a[0] + 2.0 * p_in
        p_below = 2.0 * a_t - zt * ug if has_sg else p_sub
        ps_out[t], pi_out[t] = p_below, p_above
        if not fixed:
            if ns > 0:
                _fold_step_tri(fp, st, p_below, p_above, dt, pgd, ns)
            else:
                _fold_step(fp, st, p_below, p_above, dt)
        nf[0] = kl._loss(rc * ug / a[0] + p_in, c, 0, 0, loss_g, loss_z, loss_p, sx, sy)
        if has_sg:
            ntf[0] = kl._loss(a_t - zt * ug, 0, 0, 0, sg_g, sg_z, loss_p, tsx, tsy)
            for i in range(Ns - 1):
                yi, yj = sg_areas[i], sg_areas[i + 1]
                p = 2.0 * (yi * tf[i] + yj * tb[i + 1]) / (yi + yj)
                ntf[i + 1] = kl._loss(p - tb[i + 1], 0, i + 1, 0, sg_g, sg_z, loss_p, tsx, tsy)
                ntb[i] = kl._loss(p - tf[i], 0, i, 1, sg_g, sg_z, loss_p, tsx, tsy)
            x = tf[Ns - 1]
            lung_lp += lung[1] * (x - lung_lp)
            ntb[Ns - 1] = kl._loss(p_sub - (lung[0] * x + (1.0 - lung[0]) * lung_lp), 0, Ns - 1, 1, sg_g, sg_z, loss_p,
                                   tsx, tsy)
            for i in range(Ns):
                tf[i], tb[i] = ntf[i], ntb[i]
        for i in range(N - 1):
            yi, yj = a[i] / rc, a[i + 1] / rc
            uw = 0.0
            if use_wall:
                uw = wv[i] * 2.0 * np.sqrt(np.pi * 0.5 * (a[i] + a[i + 1])) * dx
            if has_n and i == nj:
                yn = an[0] / rc
                den = yi + yj + yn
                p = (2.0 * (yi * fw[i] + yj * bw[i + 1] + yn * gb[0]) - uw) / den if den > 0.0 else 0.0
                ngf[0] = kl._loss(p - gb[0], c, 0, 0, n_g, n_z, loss_p, gsx, gsy)
            else:
                den = yi + yj
                p = (2.0 * (yi * fw[i] + yj * bw[i + 1]) - uw) / den if den > 0.0 else 0.0
            if use_wall:
                wv[i] += dt * (p - wb * wv[i] - wk * wx[i]) / wm
                wx[i] += dt * wv[i]
            nf[i + 1] = kl._loss(p - bw[i + 1], c, i + 1, 0, loss_g, loss_z, loss_p, sx, sy)
            nb[i] = kl._loss(p - fw[i], c, i, 1, loss_g, loss_z, loss_p, sx, sy)
        x0 = fw[N - 1]
        y0 = b0 * x0 + b1 * lf_x1 - a1 * lf_y1
        lf_x1, lf_y1 = x0, y0
        nb[N - 1] = kl._loss(y0, c, N - 1, 1, loss_g, loss_z, loss_p, sx, sy)
        u_lip[t] = a[N - 1] * (x0 - y0) / rc
        for i in range(N):
            fw[i], bw[i] = nf[i], nb[i]
        if has_n:
            for k in range(Nn - 1):
                yi, yj = an[k], an[k + 1]
                uh = hu * rc if k == h_at else 0.0
                p = (2.0 * (yi * gf[k] + yj * gb[k + 1]) - uh) / (yi + yj)
                if k == h_at:
                    hu += dt * (p - h_r * hu - h_cinv * hq) / h_m
                    hq += dt * hu
                ngf[k + 1] = kl._loss(p - gb[k + 1], c, k + 1, 0, n_g, n_z, loss_p, gsx, gsy)
                ngb[k] = kl._loss(p - gf[k], c, k, 1, n_g, n_z, loss_p, gsx, gsy)
            x0 = gf[Nn - 1]
            y0 = n_lip[c, 0] * x0 + n_lip[c, 1] * nl_x1 - n_lip[c, 2] * nl_y1
            nl_x1, nl_y1 = x0, y0
            ngb[Nn - 1] = kl._loss(y0, c, Nn - 1, 1, n_g, n_z, loss_p, gsx, gsy)
            u_nose[t] = an[Nn - 1] * (x0 - y0) / rc
            for k in range(Nn):
                gf[k], gb[k] = ngf[k], ngb[k]
    return u_lip, u_g, u_nose, ag_out, ps_out, pi_out, un_out


def render(shapes: list, folds: Folds | None, lung_pressure: np.ndarray | float, n_samples: int,
           oversample: int = kl.OVERSAMPLE, walls: bool = True, subglottal=None, nasal=None, port_cm: float | None = None,
           port_cm2: np.ndarray | float = 0.0, n_sect: int | None = None, closable: bool = False,
           area_internal: np.ndarray | None = None, pgd_cm: float | None = None, n_strips: int = 32,
           noise: np.ndarray | None = None) -> dict:
    """The KL waveguide driven by the body-cover folds (or, with area_internal, a prescribed area at the internal
    rate). shapes: one TubeShape per HOP frame, as `kl.render`; lung_pressure (dyn/cm^2) per 16 kHz sample or one
    value. Returns 16 kHz `audio` (d/dt of the radiated volume velocity) and `ug`, and at the internal rate `area`,
    `ps`, `pi` (P_s, P_i at the glottis) and `ug_internal`. pgd_cm (D-184): None for D-180's rectangular glottis, else
    Galindo et al.'s triangular one in n_strips strips (0 gives the strip code with no gap); noise: N_f per internal
    sample (`galindo_noise`)."""
    areas, loss, lip, length = kl._controls(shapes, oversample, n_sect, closable)
    fs_in = kl.FS * oversample
    m = n_samples * oversample
    pl = np.broadcast_to(np.asarray(lung_pressure, float), (n_samples,)) if np.ndim(lung_pressure) == 0 else np.asarray(lung_pressure, float)
    p_lung = np.interp(np.arange(m) / fs_in, np.arange(n_samples) / kl.FS, pl)
    T, L = (folds.T, folds.L) if folds is not None else (0.3, 1.6)
    kv = 12.0 * MU * T * L**2
    wall = np.array([WALL_M, WALL_B, WALL_K, 1.0 if walls else 0.0])
    nj = -1 if nasal is None else kl.port_junction(port_cm, areas.shape[1], kl.section_length(oversample))
    fp = folds.params() if folds is not None else np.zeros(17)
    agf = np.zeros(0) if area_internal is None else np.asarray(area_internal, float)[:m]
    gap = np.zeros(3) if pgd_cm is None else np.array([pgd_cm, pgo_cm2(pgd_cm), float(n_strips)])
    nz = np.zeros(0) if noise is None else np.asarray(noise, float)[:m]
    if len(nz) and len(nz) < m:
        raise ValueError("noise shorter than the render")
    u_lip, u_g, u_nose, ag, ps, pi, un = _run_bc(areas, *loss, lip, kl.HOP * oversample, fp, agf, p_lung, kv, wall, 1.0 / fs_in,
                                             kl.section_length(oversample), *kl._sub_args(subglottal, oversample),
                                             *kl._nasal_args(nasal, nj, port_cm2, len(shapes), oversample), gap, nz)
    rad = np.diff(u_lip + u_nose, prepend=0.0) * fs_in
    audio = resample_poly(rad, 1, oversample)[:n_samples]
    return {"audio": audio.astype(np.float32), "ug": resample_poly(u_g, 1, oversample)[:n_samples].astype(np.float32),
            "area": ag, "ps": ps, "pi": pi, "ug_internal": u_g, "un_internal": un, "length_cm": length, "nj": nj}
