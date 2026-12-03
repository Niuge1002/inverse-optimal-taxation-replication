"""Core routines for 'What welfare weights would a vote-maximising
designer imply?  An inverse-optimum audit of OECD marginal tax schedules'.

Units: gross earnings relative to the median full-time earner (median = 1).
The OECD average wage (AW) is placed at z_AW = m (fitted mean/median ratio), so that
L% of AW corresponds to z = (L/100) * m.

The implementation includes:
  * tail moments int_z^inf t^m dH(t) are computed ANALYTICALLY (incomplete beta for
    Singh-Maddala and Dagum, normal cdf for the lognormal): no grid truncation;
  * moment-existence conditions are enforced (power weights z^-nu need nu < a for SM,
    nu < a*p for Dagum); outside the admissible region the loss is +inf;
  * mixture weights lambda are constrained to [0, 1];
  * additional one- and two-parameter benchmarks (constant rate, constant G-bar,
    log-linear rate, RG with free normalisation, lower-tail-floored RG weights);
  * admissibility diagnostics of the implied weights (G-bar >= 0, implied g >= 0).
"""
import numpy as np
from scipy import optimize, special, stats

Z10, Z90 = stats.norm.ppf(0.1), stats.norm.ppf(0.9)


# =============================================================================
# Parametric earnings distributions with analytic partial moments
# =============================================================================
class Dist:
    """kind in {'sm', 'dagum', 'ln'}; params: sm/dagum (a, b, q|p), ln (mu, sigma)."""

    def __init__(self, kind, params):
        self.kind, self.params = kind, tuple(float(v) for v in params)

    # ---- cdf/pdf/sf/quantile ------------------------------------------------
    def cdf(self, z):
        z = np.asarray(z, float)
        if self.kind == "sm":
            a, b, q = self.params
            return 1 - (1 + (z / b) ** a) ** (-q)
        if self.kind == "dagum":
            a, b, p = self.params
            return (1 + (z / b) ** (-a)) ** (-p)
        mu, sg = self.params
        return stats.norm.cdf((np.log(z) - mu) / sg)

    def sf(self, z):
        z = np.asarray(z, float)
        if self.kind == "sm":
            a, b, q = self.params
            return (1 + (z / b) ** a) ** (-q)
        if self.kind == "dagum":
            return 1 - self.cdf(z)
        mu, sg = self.params
        return stats.norm.sf((np.log(z) - mu) / sg)

    def pdf(self, z):
        z = np.asarray(z, float)
        if self.kind == "sm":
            a, b, q = self.params
            return a * q * z ** (a - 1) / b ** a * (1 + (z / b) ** a) ** (-q - 1)
        if self.kind == "dagum":
            a, b, p = self.params
            u = (z / b) ** (-a)
            return a * p / z * u * (1 + u) ** (-p - 1)
        mu, sg = self.params
        return stats.lognorm.pdf(z, s=sg, scale=np.exp(mu))

    def quantile(self, pr):
        pr = np.asarray(pr, float)
        if self.kind == "sm":
            a, b, q = self.params
            return b * ((1 - pr) ** (-1 / q) - 1) ** (1 / a)
        if self.kind == "dagum":
            a, b, p = self.params
            return b * (pr ** (-1 / p) - 1) ** (-1 / a)
        mu, sg = self.params
        return np.exp(mu + sg * stats.norm.ppf(pr))

    def alpha(self, z):
        """Local Pareto parameter z h(z)/(1-H(z))."""
        z = np.asarray(z, float)
        return z * self.pdf(z) / self.sf(z)

    # ---- moments -------------------------------------------------------------
    def moment_exists(self, m):
        """E[Z^m] finite?"""
        if self.kind == "sm":
            a, b, q = self.params
            return (-a < m) and (m < a * q)
        if self.kind == "dagum":
            a, b, p = self.params
            return (-a * p < m) and (m < a)
        return True

    def upper_moment(self, m, z):
        """E[Z^m ; Z >= z] (analytic)."""
        z = np.atleast_1d(np.asarray(z, float))
        if not self.moment_exists(m):
            return np.full(z.shape, np.inf)
        if self.kind == "sm":
            a, b, q = self.params
            k = m / a
            u0 = (z / b) ** a
            t0 = u0 / (1 + u0)
            A_, B_ = 1 + k, q - k
            # int_{t0}^1 t^{A-1}(1-t)^{B-1} dt = B(A,B) * I_{1-t0}(B, A)
            return b ** m * q * special.beta(A_, B_) * special.betainc(B_, A_, 1 - t0)
        if self.kind == "dagum":
            # 1/Z ~ SM(a, 1/b, p):  E[Z^m; Z>=z] = E[Y^{-m}; Y <= 1/z]
            a, b, p = self.params
            mm = -m
            k = mm / a
            y0 = 1.0 / z
            u0 = (y0 * b) ** a
            t0 = u0 / (1 + u0)
            A_, B_ = 1 + k, p - k
            return (1.0 / b) ** mm * p * special.beta(A_, B_) * special.betainc(A_, B_, t0)
        mu, sg = self.params
        return np.exp(m * mu + 0.5 * m * m * sg * sg) * stats.norm.sf((np.log(z) - mu - m * sg * sg) / sg)

    def moment(self, m):
        if not self.moment_exists(m):
            return np.inf
        if self.kind == "sm":
            a, b, q = self.params
            return b ** m * q * special.beta(1 + m / a, q - m / a)
        if self.kind == "dagum":
            a, b, p = self.params
            return b ** m * p * special.beta(p + m / a, 1 - m / a)
        mu, sg = self.params
        return float(np.exp(m * mu + 0.5 * m * m * sg * sg))

    def mean(self):
        return float(self.moment(1.0))

    def lower_moment(self, m, z):
        return self.moment(m) - self.upper_moment(m, z)


# ---- fitting to decile ratios (median normalised to 1) ------------------------
def _fit_two_shape(qfun, d51, d95, a_bounds, s_bounds, starts):
    def res(th):
        a, s = np.exp(th)
        d1, d5, d9 = qfun(a, s, np.array([0.1, 0.5, 0.9]))
        return [np.log(d5 / d1) - np.log(d51), np.log(d9 / d5) - np.log(d95)]
    best = None
    for a0 in starts[0]:
        for s0 in starts[1]:
            sol = optimize.least_squares(res, [np.log(a0), np.log(s0)],
                                         bounds=([np.log(a_bounds[0]), np.log(s_bounds[0])],
                                                 [np.log(a_bounds[1]), np.log(s_bounds[1])]),
                                         xtol=1e-14, ftol=1e-14, gtol=1e-14)
            if best is None or sol.cost < best.cost:
                best = sol
    a, s = np.exp(best.x)
    at_bound = bool(np.any(np.isclose(best.x, [np.log(a_bounds[0]), np.log(s_bounds[0])], atol=1e-4)) or
                    np.any(np.isclose(best.x, [np.log(a_bounds[1]), np.log(s_bounds[1])], atol=1e-4)))
    return a, s, float(np.sqrt(2 * best.cost)), at_bound


def fit_sm(d51, d95):
    q_un = lambda a, q, pr: ((1 - pr) ** (-1 / q) - 1) ** (1 / a)
    a, q, err, bd = _fit_two_shape(q_un, d51, d95, (1.05, 60), (0.05, 40), ((2.5, 4, 7), (0.4, 1, 2.5)))
    b = 1.0 / q_un(a, q, 0.5)
    return (a, b, q), err, bd


def fit_dagum(d51, d95):
    q_un = lambda a, p, pr: (pr ** (-1 / p) - 1) ** (-1 / a)
    a, p, err, bd = _fit_two_shape(q_un, d51, d95, (1.05, 60), (0.05, 40), ((2.5, 4, 7), (0.4, 1, 2.5)))
    b = 1.0 / q_un(a, p, 0.5)
    return (a, b, p), err, bd


def fit_ln(d51, d95):
    sg = 0.5 * (np.log(d51) / (-Z10) + np.log(d95) / Z90)
    err = float(np.hypot(np.log(d51) - (-Z10) * sg, np.log(d95) - Z90 * sg))
    return (0.0, sg), err, False


def make_dist(kind, d51, d95):
    f = {"sm": fit_sm, "dagum": fit_dagum, "ln": fit_ln}[kind]
    p, err, bd = f(d51, d95)
    return Dist(kind, p), err, bd


# =============================================================================
# Welfare-weight profiles  Gbar(z) = E[g | Z >= z],  E[g] = 1
# =============================================================================
def Gbar_power(D, z, nu):
    """g(z) proportional to z^-nu (nu = 1: relative-gain weights). +inf if moment undefined."""
    z = np.asarray(z, float)
    if abs(nu) < 1e-12:
        return np.ones_like(z)
    M = D.moment(-nu)
    if not np.isfinite(M):
        return np.full(z.shape, np.nan)
    return D.upper_moment(-nu, z) / (D.sf(z) * M)


def Gbar_rg(D, z):
    return Gbar_power(D, z, 1.0)


def Gbar_rg_floor(D, z, zf):
    """g proportional to 1/max(z, zf): relative-gain weights with a lower-tail floor."""
    z = np.asarray(z, float)
    Hf = float(D.cdf(zf))
    tot = Hf / zf + float(D.upper_moment(-1.0, zf)[0])
    up = np.where(z >= zf, D.upper_moment(-1.0, np.maximum(z, zf)),
                  (Hf - D.cdf(z)) / zf + float(D.upper_moment(-1.0, zf)[0]))
    return up / (D.sf(z) * tot)


def Gbar_mpm(D, z, zc=1.0):
    """Median point-mass weights (all social weight on the median earner).  Relaxed
    benchmark only: it is NOT the Brett-Weymark (2017) median-voter optimum, which
    requires bunching and incentive-compatibility constraints not imposed here."""
    z = np.asarray(z, float)
    return np.where(z < zc, 1.0 / D.sf(z), 0.0)


def Gbar_src(D, z, zc=1.0):
    """Saturated relative-gain coalition: g ~ 1/z below zc, zero above."""
    z = np.asarray(z, float)
    Tc = float(D.upper_moment(-1.0, zc)[0])
    tot = D.moment(-1.0) - Tc
    num = np.clip(D.upper_moment(-1.0, np.minimum(z, zc)) - Tc, 0, None)
    return np.where(z < zc, num / (D.sf(z) * tot), 0.0)


# =============================================================================
# Inverse optimum: model fitting in x = tau/(1-tau) space
#     x(z) = (1 - Gbar(z)) / (e(z) * alpha(z))            [Saez 2001, eq. (19)]
# =============================================================================
def x_to_tau(x):
    """Map x = tau/(1-tau) to tau, truncating predicted rates to [-100%, 99%]
    (x in [-0.5, 99]); rates outside this range have no economic meaning."""
    x = np.asarray(x, float)
    xc = np.clip(x, -0.5, 99.0)
    return xc / (1 + xc)


def _k_fit(u, x, w):
    den = np.sum(w * u * u)
    return np.sum(w * u * x) / den if den > 1e-14 else np.nan


def fit_onepar(u, x, w):
    """x = k*u with k >= 0 (k = 1/e). Returns k, loss."""
    k = _k_fit(u, x, w)
    if not np.isfinite(k) or k < 0:
        k = 0.0
    return k, float(np.sum(w * (k * u - x) ** 2))


def fit_mixture(uA, uX, x, w, grid=np.linspace(0, 1, 201)):
    """x = k*((1-lam)*uA + lam*uX), lam in [0,1], k >= 0."""
    best = None
    for lam in grid:
        u = (1 - lam) * uA + lam * uX
        k, L = fit_onepar(u, x, w)
        if best is None or L < best[0] - 1e-15:
            best = (L, lam, k)
    return dict(loss=best[0], lam=float(best[1]), k=float(best[2]),
                lam_at_lower=bool(best[1] <= 1e-9), lam_at_upper=bool(best[1] >= 1 - 1e-9))


def wls(yv, Xm, w):
    W = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(Xm * W[:, None], yv * W, rcond=None)
    return beta


NU_GRID = np.round(np.arange(-1.0, 6.0001, 0.02), 4)


def fit_power(D, z, al, x, w, egrad=None, nu_grid=NU_GRID):
    """Profile loss over nu (k concentrated out). Returns dict with profile."""
    rel = np.ones_like(z) if egrad is None else egrad
    prof = np.full(len(nu_grid), np.inf)
    ks = np.full(len(nu_grid), np.nan)
    for i, nu in enumerate(nu_grid):
        G = Gbar_power(D, z, nu)
        if not np.all(np.isfinite(G)):
            continue
        u = (1 - G) / (al * rel)
        k, L = fit_onepar(u, x, w)
        if k <= 0:
            continue
        prof[i], ks[i] = L, k
    if not np.any(np.isfinite(prof)):
        return dict(nu=np.nan, loss=np.nan, profile=prof)
    i = int(np.argmin(prof))
    adm = np.isfinite(prof)
    nu_lo_adm, nu_hi_adm = nu_grid[adm].min(), nu_grid[adm].max()
    return dict(nu=float(nu_grid[i]), loss=float(prof[i]), k=float(ks[i]), profile=prof,
                at_lower=bool(nu_grid[i] <= nu_lo_adm + 1e-9), at_upper=bool(nu_grid[i] >= nu_hi_adm - 1e-9),
                nu_max_admissible=float(nu_hi_adm))


def implied_weight_diagnostics(D, z, x, al, e):
    """G_emp = 1 - e*alpha*x.  Admissible iff G_emp >= 0 and S(z)G_emp(z) non-increasing
    (implied pointwise weights g >= 0).  Returns shares of (density-weighted) points."""
    G = 1 - e * al * x
    S = D.sf(z)
    w = D.pdf(z); w = w / w.sum()
    SG = S * G
    # smooth over +/-5 grid points to avoid spurious violations from rounding
    k = 5
    inc = np.zeros_like(z, bool)
    for i in range(len(z)):
        j = min(len(z) - 1, i + k)
        if j > i:
            inc[i] = SG[j] > SG[i] + 1e-4
    return dict(share_G_neg=float(np.sum(w * (G < 0))), n_G_neg=int(np.sum(G < 0)),
                share_g_neg=float(np.sum(w * inc)), min_G=float(G.min()))


def fit_all(D, z, tau, w, lc_slope=None, e_fixed=(0.25,)):
    """Fit all benchmark families to an observed marginal-rate schedule.

    lc_slope: d ln LC / d ln z (labour-cost base); alpha is converted to the
    labour-cost density, alpha_LC = alpha / lc_slope.  Weighted LS in x space."""
    w = w / w.sum()
    al = D.alpha(z)
    if lc_slope is not None:
        al = al / lc_slope
    x = tau / (1 - tau)
    out = dict(npts=int(len(z)), rmseT_ZERO=float(np.sqrt(np.sum(w * tau ** 2))))
    if np.sum(w * x * x) < 1e-10:
        out["degenerate"] = 1
        return out, None
    out["degenerate"] = 0
    sx = float(np.sum(w * x * x))
    out["sx"] = sx
    rmT = lambda xp: float(np.sqrt(np.sum(w * (x_to_tau(xp) - tau) ** 2)))
    rec = {}

    def store(name, xp, npar, extra=None):
        rec[name] = xp
        out[f"lossX_{name}"] = float(np.sum(w * (xp - x) ** 2) / sx)
        out[f"rmseT_{name}"] = rmT(xp)
        out[f"npar_{name}"] = npar
        if extra:
            out.update({f"{k}_{name}": v for k, v in extra.items()})

    A = 1 - Gbar_rg(D, z)
    # RG, e free
    k, _ = fit_onepar(A / al, x, w)
    out["e_RG"] = float(1 / k) if k > 0 else np.inf
    store("RG", k * A / al, 1)
    # RG with free normalisation  x = k1*(1/al) - k2*(Gbar/al)
    G = Gbar_rg(D, z)
    b = wls(x, np.column_stack([1 / al, -G / al]), w)
    store("RGK", b[0] / al - b[1] * G / al, 2, dict(kappa=float(b[1] / b[0]) if b[0] != 0 else np.nan))
    # lower-tail floors
    for pf in (0.05, 0.10):
        zf = float(D.quantile(pf))
        Af = 1 - Gbar_rg_floor(D, z, zf)
        kf, _ = fit_onepar(Af / al, x, w)
        store(f"RGF{int(pf*100):02d}", kf * Af / al, 1, dict(e=float(1 / kf) if kf > 0 else np.inf))
    # constant rate
    kc = float(np.sum(w * x))
    store("CR", np.full_like(x, kc), 1, dict(tau=float(kc / (1 + kc))))
    # constant Gbar (x proportional to 1/alpha)
    kg, _ = fit_onepar(1 / al, x, w)
    store("CG", kg / al, 1)
    # log-linear in log z
    b = wls(x, np.column_stack([np.ones_like(z), np.log(z)]), w)
    store("LL", b[0] + b[1] * np.log(z), 2, dict(slope=float(b[1])))
    # power family
    pw = fit_power(D, z, al, x, w)
    if np.isfinite(pw["nu"]):
        Gp = Gbar_power(D, z, pw["nu"])
        store("POW", pw["k"] * (1 - Gp) / al, 2, dict(nu=pw["nu"], e=1 / pw["k"], at_lower=pw["at_lower"],
                                                     at_upper=pw["at_upper"], numax=pw["nu_max_admissible"]))
    # constrained mixtures
    for nm, X in (("MPM", 1 - Gbar_mpm(D, z)), ("SRC", 1 - Gbar_src(D, z))):
        r = fit_mixture(A / al, X / al, x, w)
        xp = r["k"] * ((1 - r["lam"]) * A + r["lam"] * X) / al
        store(f"MIX{nm}", xp, 2, dict(lam=r["lam"], lam_at_lower=r["lam_at_lower"], lam_at_upper=r["lam_at_upper"]))
        # unconstrained diagnostic
        b = wls(x, np.column_stack([A / al, (X - A) / al]), w)
        out[f"lamU_MIX{nm}"] = float(b[1] / b[0]) if b[0] > 0 else np.nan
    # fixed elasticity RG
    for e in e_fixed:
        tag = f"e{int(round(e * 100)):03d}"
        store(f"RG_{tag}", A / (e * al), 0)
    # descriptive
    y = al * x
    out["corr_y_A"] = float(np.corrcoef(y, A)[0, 1]) if np.std(y) > 0 else np.nan
    # admissibility at fitted RG elasticity and at e = 0.25
    if np.isfinite(out["e_RG"]):
        dg = implied_weight_diagnostics(D, z, x, al, out["e_RG"])
        out.update({f"adm_RG_{k}": v for k, v in dg.items()})
    dg = implied_weight_diagnostics(D, z, x, al, 0.25)
    out.update({f"adm_e025_{k}": v for k, v in dg.items()})
    out["pow_profile"] = pw["profile"]
    return out, rec


def predict_holdout(D, z, tau, w, train, test, lc_slope=None):
    """Fit each model on 'train' points, predict 'test' points; returns rmse in tau space."""
    al_full = D.alpha(z) if lc_slope is None else D.alpha(z) / lc_slope
    x = tau / (1 - tau)
    wt = w[train] / w[train].sum()
    wv = w[test] / w[test].sum()
    A = 1 - Gbar_rg(D, z)
    G = 1 - A
    pred = {}
    k, _ = fit_onepar(A[train] / al_full[train], x[train], wt); pred["RG"] = k * A / al_full
    b = wls(x[train], np.column_stack([1 / al_full[train], -G[train] / al_full[train]]), wt)
    pred["RGK"] = b[0] / al_full - b[1] * G / al_full
    kc = float(np.sum(wt * x[train])); pred["CR"] = np.full_like(x, kc)
    kg, _ = fit_onepar(1 / al_full[train], x[train], wt); pred["CG"] = kg / al_full
    b = wls(x[train], np.column_stack([np.ones(train.sum()), np.log(z[train])]), wt)
    pred["LL"] = b[0] + b[1] * np.log(z)
    pw = fit_power(D, z[train], al_full[train], x[train], wt)
    if np.isfinite(pw["nu"]):
        pred["POW"] = pw["k"] * (1 - Gbar_power(D, z, pw["nu"])) / al_full
    for nm, X in (("MPM", 1 - Gbar_mpm(D, z)), ("SRC", 1 - Gbar_src(D, z))):
        r = fit_mixture(A[train] / al_full[train], X[train] / al_full[train], x[train], wt)
        pred[f"MIX{nm}"] = r["k"] * ((1 - r["lam"]) * A + r["lam"] * X) / al_full
    out = {}
    for m, xp in pred.items():
        out[m] = float(np.sqrt(np.sum(wv * (x_to_tau(xp[test]) - tau[test]) ** 2)))
    out["ZERO"] = float(np.sqrt(np.sum(wv * tau[test] ** 2)))
    return out
