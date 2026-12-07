"""Titze (2002)'s bar-plate body-cover glottis in the KL waveguide (D-181; opt-in, nothing else uses it).

The model: Titze (2002), JASA 111(1), 367-376, doi:10.1121/1.1417526, Appendix: the cover a plate rotating (theta)
about the nodal point z_n and translating (xi), on a body mass (A1-A3, linear springs); the glottal area along the
medial surface (A4-A6, minimum half-width DELTA); intraglottal pressures with flow detachment at min(a2, 1.2 a1)
(A7-A28); forces and torque with and without contact (A14-A21, A29-A47); the flow from the arriving waves (A48-A54).
Constants from muscle activation: Titze & Story (2002)'s rules for the bar-plate version (Eqs. 34, 40-42, 49-50,
55-63; `bodycover.rules` gives the posture and stresses, mucosa eps2 -0.35 as D-180 amendment 3). Damping 0.1 of
critical on all three motions (Titze 2002). cgs units.

Coupling (`render`): Titze's flow (A53) from KL's arriving waves, A_s the trachea's first section and A_e the tract's
first section; the departing waves as KL launches them (A49, A51). `kl._run` is not touched.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.signal import resample_poly

from . import bodycover as bcv
from . import kl
from .tube import C_CM_S, RHO, WALL_B, WALL_K, WALL_M

ZETA_BP = 0.1
DELTA = 1.0e-5  # cm, the minimum half-width (D-181)


@dataclass
class Plate:
    a_ct: float
    a_ta: float
    a_lc: float
    L: float
    T: float
    zn: float
    xi0n: float
    th0: float
    m: float
    Ic: float
    M: float
    k: float
    kappa: float
    K: float

    def params(self, zeta: tuple = (ZETA_BP, ZETA_BP, ZETA_BP)) -> np.ndarray:
        """zeta: damping ratios of the cover's translation, its rotation and the body (D-182 fits them)."""
        b = 2 * zeta[0] * np.sqrt(self.k * self.m)
        bc = 2 * zeta[1] * np.sqrt(self.kappa * self.Ic)
        B = 2 * zeta[2] * np.sqrt(self.K * self.M)
        return np.array([self.L, self.T, self.zn, self.xi0n, self.th0, self.m, self.Ic, self.M, self.k, self.kappa,
                         self.K, b, bc, B, DELTA], float)


def rules(a_ct: float, a_ta: float, a_lc: float, xi01: float | None = None, xi02: float | None = None) -> Plate:
    """Titze & Story (2002) for the bar-plate model: kappa (Eq. 40), k (41), m (42), I_c (34), K (49), M (50); the
    posture from Eqs. 55-63, with tan(theta0) = (xi01 - xi02) / T and xi0n = xi02 + (T - z_n) tan(theta0)."""
    f = bcv.rules(a_ct, a_ta, a_lc)  # posture, depths and the three-mass constants (for K, M)
    eps, L, T, zn, Dc = f.eps, f.L, f.T, f.zn, f.Dc
    s_lig = bcv.passive(eps, "lig")
    s_c = (bcv.passive(eps, "muc") * bcv.D_MUC + 0.5 * s_lig * bcv.D_LIG) / Dc
    r = zn / T
    g = 1.0 / 3.0 - r * (1.0 - r)
    kappa = 0.5 * bcv.MU_C * L * T * Dc + np.pi**2 * s_c * (Dc / L) * T**3 * g
    k = 2 * bcv.MU_C * (L * T / Dc) + np.pi**2 * s_c * (Dc / L) * T
    m = bcv.RHO_T * L * T * Dc
    Ic = bcv.RHO_T * L * Dc * T**3 * g
    x1 = f.xi01 if xi01 is None else xi01  # a posture override (D-182: Titze & Story's "nearly rectangular" case)
    x2 = f.xi02 if xi02 is None else xi02
    tan0 = (x1 - x2) / T
    return Plate(a_ct, a_ta, a_lc, L, T, zn, x2 + (T - zn) * tan0, float(np.arctan(tan0)), m, Ic, f.M, k, kappa, f.K)


@njit(cache=True)
def _geom(p, s):
    """(a1, a2, a_n, tan(theta0 + theta), entry half-width) from state s = (theta, xi, xib, dtheta, dxi, dxib)."""
    L, T, zn, xi0n, th0, dl = p[0], p[1], p[2], p[3], p[4], p[14]
    tn = np.tan(th0 + s[0])
    h1 = xi0n + zn * tn + s[1]
    h2 = xi0n - (T - zn) * tn + s[1]
    return 2 * L * max(dl, h1), 2 * L * max(dl, h2), 2 * L * max(dl, xi0n + s[1]), tn, h1, h2


@njit(cache=True)
def _detach(p, a1, a2, tn, h1):
    """(a_d, z_d): attached flow through a convergent glottis (A18-A19: z_d = T); a divergent one detaches at
    min(a2, 1.2 a1) (A26, A28)."""
    T = p[1]
    if a2 <= a1 or tn >= 0.0:
        return a2, T
    zd = min(T, max(0.0, -0.2 / tn * h1))
    return min(a2, 1.2 * a1), zd


@njit(cache=True)
def _forces(p, s, ps, pe, pkd):
    """(F_a, T_a): A14-A21 without contact, A29-A47 with it."""
    L, T, zn, xi0n, dl = p[0], p[1], p[2], p[3], p[14]
    a1, a2, an, tn, h1, h2 = _geom(p, s)
    c1, c2 = h1 <= dl, h2 <= dl
    if not c1 and not c2:
        ad, zd = _detach(p, a1, a2, tn, h1)
        if zd >= T:  # convergent: attached throughout
            fl = L * zn * (ps - a2 * a2 / (an * a1) * pkd)
            fu = L * (T - zn) * (ps - a2 / an * pkd)
        elif zd <= zn:
            fl = L * zn * ps - L * (zn - zd + ad / a1 * zd) * pkd
            fu = L * (T - zn) * (ps - pkd)
        else:
            fl = L * zn * (ps - ad * ad / (an * a1) * pkd)
            fu = L * (T - zn) * ps - L * ((T - zd) + ad / an * (zd - zn)) * pkd
    else:
        ph = 0.5 * (ps + pe)
        if abs(tn) > 1e-12:
            zc = min(T, max(0.0, zn + (xi0n + s[1]) / tn))
        else:
            zc = zn
        if c1 and c2:
            fl, fu = L * zn * ph, L * (T - zn) * ph
        elif c2:  # upper contact only
            if zc >= zn:
                fl, fu = L * zn * ps, L * (zc - zn) * ps + L * (T - zc) * ph
            else:
                fl, fu = L * zc * ps + L * (zn - zc) * ph, L * (T - zn) * ph
        else:  # lower contact only
            if zc < zn:
                fl, fu = L * zc * ph + L * (zn - zc) * pe, L * (T - zn) * pe
            else:
                fl, fu = L * zn * ph, L * (zc - zn) * ph + L * (T - zc) * pe
    return fl + fu, fl * zn / 2.0 - fu * (T - zn) / 2.0


@njit(cache=True)
def _step(p, s, fa, ta, dt):
    """A1-A3 by semi-implicit Euler; s changed in place."""
    m, Ic, M, k, kappa, K, b, bc, B = p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13]
    th, xi, xb, dth, dxi, dxb = s[0], s[1], s[2], s[3], s[4], s[5]
    ath = (ta - bc * dth - kappa * th) / Ic
    axi = (fa - b * (dxi - dxb) - k * (xi - xb)) / m
    axb = (-b * (dxb - dxi) - k * (xb - xi) - K * xb - B * dxb) / M
    s[3] = dth + dt * ath
    s[4] = dxi + dt * axi
    s[5] = dxb + dt * axb
    s[0] = th + dt * s[3]
    s[1] = xi + dt * s[4]
    s[2] = xb + dt * s[5]


@njit(cache=True)
def flow(ad, a_s, a_e, ps_in, pe_in):
    """A52-A54 solved for the flow from the arriving waves (P_s+, P_e-): (u, k_e)."""
    x = ad / a_e
    ke = 2.0 * x * (1.0 - x)
    astar = a_s * a_e / (a_s + a_e)
    d = ps_in - pe_in
    r = ad / astar
    u = ad * C_CM_S / (1.0 - ke) * (-r + np.sqrt(r * r + 4.0 * (1.0 - ke) * abs(d) / (RHO * C_CM_S * C_CM_S)))
    return (u if d >= 0.0 else -u), ke


@njit(cache=True)
def decoupled(p, ps, n, dt):
    """No tract (P_e = 0, k_e = 0): the photoglottographic area (A55) per step."""
    s = np.zeros(6)
    out = np.empty(n)
    for i in range(n):
        a1, a2, an, tn, h1, h2 = _geom(p, s)
        out[i] = max(0.0, min(2 * p[0] * h1, 2 * p[0] * h2))
        fa, ta = _forces(p, s, ps, 0.0, ps)
        _step(p, s, fa, ta, dt)
    return out


@njit(cache=True)
def _run_bp(areas, loss_g, loss_z, loss_p, lip, step, fp, ag_fixed, p_lung, wall, dt, dx,
            sg_areas, sg_g, sg_z, lung, nj, n_areas, n_g, n_z, n_lip, helm):
    """`kl._run` (coupled, with the trachea) with the bar-plate folds and Titze's flow; or, if ag_fixed is non-empty,
    the same flow law through a prescribed (detachment) area. Returns (lip, glottal, nostril volume velocity, A55 area,
    P_s, P_e) per internal sample."""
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
    tf, tb, ntf, ntb = np.zeros(Ns), np.zeros(Ns), np.zeros(Ns), np.zeros(Ns)
    tsx, tsy = np.zeros((2, Ns, K)), np.zeros((2, Ns, K))
    lung_lp = 0.0
    has_n = nj >= 0
    Nn = n_areas.shape[1]
    gf, gb, ngf, ngb = np.zeros(Nn), np.zeros(Nn), np.zeros(Nn), np.zeros(Nn)
    gsx, gsy = np.zeros((2, Nn, K)), np.zeros((2, Nn, K))
    an_ = np.empty(Nn)
    nl_x1, nl_y1 = 0.0, 0.0
    h_at, h_m, h_r, h_cinv = int(helm[0]), helm[1], helm[2], helm[3]
    hu, hq = 0.0, 0.0
    u_lip, u_g, u_nose = np.zeros(M), np.zeros(M), np.zeros(M)
    ag_out, ps_out, pe_out, ad_out = np.zeros(M), np.zeros(M), np.zeros(M), np.zeros(M)
    wm, wb, wk, use_wall = wall[0], wall[1], wall[2], wall[3] > 0.0
    fixed = len(ag_fixed) > 0
    st = np.zeros(6)
    a_s = sg_areas[0]
    zt = rc / a_s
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
                an_[k] = n_areas[c, k] if w == 0.0 else (1.0 - w) * n_areas[c, k] + w * n_areas[c + 1, k]
        b0, b1, a1_ = lip[c, 0], lip[c, 1], lip[c, 2]
        p_sub = p_lung[t]
        p_in = bw[0]  # P_e-
        a_t = tb[0]  # P_s+
        a_e = a[0]
        if fixed:
            ad = ag_fixed[t]
            ag = ad
        else:
            g1, g2, gn, tn, h1, h2 = _geom(fp, st)
            ad, zd = _detach(fp, g1, g2, tn, h1)
            ag = max(0.0, min(2 * fp[0] * h1, 2 * fp[0] * h2))
        ug, ke = flow(max(ad, 1e-12), a_s, a_e, a_t, p_in)
        u_g[t] = ug
        ag_out[t] = ag
        ad_out[t] = ad
        pe = 2.0 * p_in + rc * ug / a_e
        ps = 2.0 * a_t - zt * ug
        ps_out[t], pe_out[t] = ps, pe
        if not fixed:
            fa, ta = _forces(fp, st, ps, pe, (ps - pe) / (1.0 - ke))
            _step(fp, st, fa, ta, dt)
        nf[0] = kl._loss(rc * ug / a[0] + p_in, c, 0, 0, loss_g, loss_z, loss_p, sx, sy)
        ntf[0] = kl._loss(a_t - zt * ug, 0, 0, 0, sg_g, sg_z, loss_p, tsx, tsy)
        for i in range(Ns - 1):
            yi, yj = sg_areas[i], sg_areas[i + 1]
            p = 2.0 * (yi * tf[i] + yj * tb[i + 1]) / (yi + yj)
            ntf[i + 1] = kl._loss(p - tb[i + 1], 0, i + 1, 0, sg_g, sg_z, loss_p, tsx, tsy)
            ntb[i] = kl._loss(p - tf[i], 0, i, 1, sg_g, sg_z, loss_p, tsx, tsy)
        x = tf[Ns - 1]
        lung_lp += lung[1] * (x - lung_lp)
        ntb[Ns - 1] = kl._loss(p_sub - (lung[0] * x + (1.0 - lung[0]) * lung_lp), 0, Ns - 1, 1, sg_g, sg_z, loss_p, tsx, tsy)
        for i in range(Ns):
            tf[i], tb[i] = ntf[i], ntb[i]
        for i in range(N - 1):
            yi, yj = a[i] / rc, a[i + 1] / rc
            uw = 0.0
            if use_wall:
                uw = wv[i] * 2.0 * np.sqrt(np.pi * 0.5 * (a[i] + a[i + 1])) * dx
            if has_n and i == nj:
                yn = an_[0] / rc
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
        y0 = b0 * x0 + b1 * lf_x1 - a1_ * lf_y1
        lf_x1, lf_y1 = x0, y0
        nb[N - 1] = kl._loss(y0, c, N - 1, 1, loss_g, loss_z, loss_p, sx, sy)
        u_lip[t] = a[N - 1] * (x0 - y0) / rc
        for i in range(N):
            fw[i], bw[i] = nf[i], nb[i]
        if has_n:
            for k in range(Nn - 1):
                yi, yj = an_[k], an_[k + 1]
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
            u_nose[t] = an_[Nn - 1] * (x0 - y0) / rc
            for k in range(Nn):
                gf[k], gb[k] = ngf[k], ngb[k]
    return u_lip, u_g, u_nose, ag_out, ps_out, pe_out, ad_out


def render(shapes: list, plate: Plate | None, lung_pressure, n_samples: int, subglottal, oversample: int = kl.OVERSAMPLE,
           walls: bool = True, nasal=None, port_cm: float | None = None, port_cm2=0.0, n_sect: int | None = None,
           closable: bool = False, area_internal: np.ndarray | None = None, zeta: tuple = (ZETA_BP, ZETA_BP, ZETA_BP)) -> dict:
    """As `bodycover.render`, with the bar-plate folds (a subglottal tract is required: A_s is its first section)."""
    areas, loss, lip, length = kl._controls(shapes, oversample, n_sect, closable)
    fs_in = kl.FS * oversample
    m = n_samples * oversample
    pl = np.full(n_samples, float(lung_pressure)) if np.ndim(lung_pressure) == 0 else np.asarray(lung_pressure, float)
    p_lung = np.interp(np.arange(m) / fs_in, np.arange(n_samples) / kl.FS, pl)
    wall = np.array([WALL_M, WALL_B, WALL_K, 1.0 if walls else 0.0])
    nj = -1 if nasal is None else kl.port_junction(port_cm, areas.shape[1], kl.section_length(oversample))
    fp = plate.params(zeta) if plate is not None else np.zeros(15)
    agf = np.zeros(0) if area_internal is None else np.asarray(area_internal, float)[:m]
    u_lip, u_g, u_nose, ag, ps, pe, ad = _run_bp(areas, *loss, lip, kl.HOP * oversample, fp, agf, p_lung, wall, 1.0 / fs_in,
                                             kl.section_length(oversample), *kl._sub_args(subglottal, oversample),
                                             *kl._nasal_args(nasal, nj, port_cm2, len(shapes), oversample))
    rad = np.diff(u_lip + u_nose, prepend=0.0) * fs_in
    audio = resample_poly(rad, 1, oversample)[:n_samples]
    return {"audio": audio.astype(np.float32), "ug": resample_poly(u_g, 1, oversample)[:n_samples].astype(np.float32),
            "area": ag, "ad": ad, "ps": ps, "pe": pe, "ug_internal": u_g, "length_cm": length, "nj": nj}
