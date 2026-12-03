"""Empirical analysis pipeline.

usage: python3 iot2_run.py <data_dir> <out_dir>      env: NPROC, NBOOT, NPERM, NBOOT_POOL
All paths are taken from the command line; the script can be run from any directory.
"""
import os, sys, json, time, platform
import numpy as np, pandas as pd, scipy
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iot2_core import *

DATA, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(OUT, exist_ok=True)
NPROC = int(os.environ.get("NPROC", "32"))
NBOOT = int(os.environ.get("NBOOT", "500"))
NPERM = int(os.environ.get("NPERM", "9999"))
NBP = int(os.environ.get("NBOOT_POOL", "2000"))
SEED = 20261003
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

# ------------------------------------------------------------------ data
sch = pd.read_csv(f"{DATA}/tw_schedule_2025.csv")
assert set(sch.TIME_PERIOD.unique()) == {2025}, "schedule file must contain tax year 2025 only"
sch["L"] = sch.INCOME_PRINCIPAL.str.replace("AW", "").astype(int)
mom = pd.read_csv(f"{DATA}/earn_moments.csv")
pit = pd.read_csv(f"{DATA}/pit_mr_panel.csv")
top = pd.read_csv(f"{DATA}/pit_top_panel.csv")
gini = pd.read_csv(f"{DATA}/idd_gini.csv")
vd = pd.read_csv(f"{DATA}/vdem_oecd.csv")
COUNTRIES = sorted(c for c in sch.REF_AREA.unique() if c != "OECD_REP")
LV = np.arange(50, 251)
BANDS = [(50, 99), (100, 149), (150, 199), (200, 250)]
BLOCKS = [(lo, lo + 24) for lo in range(50, 225, 25)]
BLOCKS[-1] = (225, 250)


def schedule(c, meas="MR_TW", hh="S_C0"):
    s = sch[(sch.REF_AREA == c) & (sch.MEASURE == meas) & (sch.HOUSEHOLD_TYPE == hh)].set_index("L").OBS_VALUE
    return s.reindex(LV).values / (100.0 if meas not in ("LC", "GWE") else 1.0)


def lc_slope(c, hh="S_C0", half=5):
    """d ln(labour cost) / d ln(gross earnings), local log-log slope over +/-half points."""
    lc, gw = schedule(c, "LC", hh), schedule(c, "GWE", hh)
    if not (np.all(np.isfinite(lc)) and np.all(np.isfinite(gw))):
        return None
    llc, lgw = np.log(lc), np.log(gw)
    out = np.empty(len(LV))
    for i in range(len(LV)):
        j0, j1 = max(0, i - half), min(len(LV), i + half + 1)
        out[i] = np.polyfit(lgw[j0:j1], llc[j0:j1], 1)[0]
    return out


def moments(c, year=2025, window=0):
    m = mom[(mom.REF_AREA == c) & mom.d51.notna() & mom.d95.notna() & (mom.TIME_PERIOD <= year)].sort_values("TIME_PERIOD")
    if len(m) == 0:
        return None
    last = m.iloc[-1]
    if window > 0:
        mm = m[m.TIME_PERIOD > last.TIME_PERIOD - window]
        d51, d95 = np.exp(np.log(mm.d51).mean()), np.exp(np.log(mm.d95).mean())
    else:
        d51, d95 = last.d51, last.d95
    mo = m.dropna(subset=["mean_med"])
    return dict(year=int(last.TIME_PERIOD), d51=float(d51), d95=float(d95),
                m_obs=float(mo.iloc[-1].mean_med) if len(mo) else np.nan,
                lp=float(m.dropna(subset=["lp"]).iloc[-1].lp) if m.lp.notna().any() else np.nan,
                hp=float(m.dropna(subset=["hp"]).iloc[-1].hp) if m.hp.notna().any() else np.nan)


MAIN = dict(base="LC", dist="sm", hh="S_C0", lrange=(50, 250), weights="density", window=0, mmode="fit")
VARIANTS = {
    "main": {},
    "gross_npmtr": dict(base="GROSS"),
    "lc_without_conversion": dict(base="LC_RAW"),
    "dagum": dict(dist="dagum"),
    "lognormal": dict(dist="ln"),
    "couple2kids": dict(hh="C_C2"),
    "range67_200": dict(lrange=(67, 200)),
    "uniform_w": dict(weights="uniform"),
    "moments_3yr": dict(window=3),
    "m_observed": dict(mmode="obs"),
}


def setup(c, base="LC", dist="sm", hh="S_C0", lrange=(50, 250), weights="density", window=0, mmode="fit",
          d51=None, d95=None, mscale=1.0):
    M = moments(c, window=window)
    if M is None:
        return None
    d51 = M["d51"] if d51 is None else d51
    d95 = M["d95"] if d95 is None else d95
    D, ferr, fbd = make_dist(dist, d51, d95)
    m = D.mean() if mmode == "fit" else (M["m_obs"] if np.isfinite(M["m_obs"]) else D.mean())
    m *= mscale
    meas = "NPMTR" if base == "GROSS" else "MR_TW"
    tau = schedule(c, meas, hh)
    sl = lc_slope(c, hh) if base == "LC" else None
    excl = LV[np.isfinite(tau) & (tau >= 0.99)].tolist()
    sel = (LV >= lrange[0]) & (LV <= lrange[1]) & np.isfinite(tau) & (tau < 0.99)
    if sl is not None:
        sel &= np.isfinite(sl) & (sl > 0)
    z = LV / 100.0 * m
    w = D.pdf(z) if weights == "density" else np.ones_like(z)
    return dict(D=D, M=M, m=m, tau=tau, sl=sl, sel=sel, z=z, w=w, ferr=ferr, fbd=fbd, excl=excl, d51=d51, d95=d95)


def analyse(c, **kw):
    S = setup(c, **kw)
    if S is None:
        return None, None
    sel = S["sel"]
    r, _ = fit_all(S["D"], S["z"][sel], S["tau"][sel], S["w"][sel],
                   lc_slope=None if S["sl"] is None else S["sl"][sel])
    prof = r.pop("pow_profile", None)
    r.update(country=c, m=S["m"], fit_err=S["ferr"], fit_at_bound=S["fbd"], d51=S["d51"], d95=S["d95"],
             dist_year=S["M"]["year"], excluded_L=";".join(map(str, S["excl"])),
             shape1=S["D"].params[0], shape2=S["D"].params[-1])
    return r, prof


def run_variant(args):
    c, vname = args
    kw = dict(MAIN); kw.update(VARIANTS[vname])
    try:
        r, prof = analyse(c, **kw)
    except Exception as ex:
        return dict(country=c, variant=vname, error=repr(ex)), None
    if r is None:
        return None, None
    r["variant"] = vname
    return r, prof


# ------------------------------------------------------------------ hold-out prediction
HOLD = {f"lobo_{lo}_{hi}": ("band", (lo, hi)) for lo, hi in BANDS}
HOLD["extrap_up"] = ("train", (50, 150))
HOLD["extrap_down"] = ("train", (100, 250))


def run_holdout(args):
    c, vname = args
    kw = dict(MAIN); kw.update(VARIANTS[vname])
    S = setup(c, **kw)
    if S is None:
        return []
    sel = S["sel"] & (S["tau"] is not None)
    tau = S["tau"]
    x = np.where(sel, tau / (1 - np.where(sel, tau, 0)), 0)
    if np.sum(S["w"][sel] * x[sel] ** 2) < 1e-10:
        return []
    rows = []
    for name, (kind, (lo, hi)) in HOLD.items():
        inb = (LV >= lo) & (LV <= hi)
        if kind == "band":
            train, test = sel & ~inb, sel & inb
        else:
            train, test = sel & inb, sel & ~inb
        if train.sum() < 10 or test.sum() < 5:
            continue
        idx = np.where(sel)[0]
        tr, te = train[idx], test[idx]
        res = predict_holdout(S["D"], S["z"][idx], tau[idx], S["w"][idx], tr, te,
                              lc_slope=None if S["sl"] is None else S["sl"][idx])
        res.update(country=c, variant=vname, holdout=name)
        rows.append(res)
    return rows


# ------------------------------------------------------------------ elasticity gradient
def run_egrad(c):
    S = setup(c, **MAIN)
    sel = S["sel"]
    z, tau, w = S["z"][sel], S["tau"][sel], S["w"][sel] / S["w"][sel].sum()
    al = S["D"].alpha(z) / S["sl"][sel]
    x = tau / (1 - tau)
    if np.sum(w * x * x) < 1e-10:
        return []
    rows = []
    for kap in (-0.5, -0.25, 0.0, 0.25, 0.5):
        eg = (z / S["m"]) ** kap
        pw = fit_power(S["D"], z, al, x, w, egrad=eg)
        A = 1 - Gbar_rg(S["D"], z)
        k, L = fit_onepar(A / (al * eg), x, w)
        rows.append(dict(country=c, kappa=kap, nu=pw["nu"], nu_at_upper=pw.get("at_upper"), nu_at_lower=pw.get("at_lower"),
                         lossX_POW=pw["loss"] / np.sum(w * x * x), lossX_RG=L / np.sum(w * x * x),
                         e0_RG=1 / k if k > 0 else np.inf))
    return rows


# ------------------------------------------------------------------ sensitivity intervals
BKEYS = ["e_RG", "nu_POW", "lam_MIXMPM", "lam_MIXSRC", "lossX_RG", "lossX_CR", "lossX_LL", "rmseT_RG", "rmseT_CR"]


def run_boot(c):
    rng = np.random.default_rng(SEED + sum(map(ord, c)))
    S0 = setup(c, **MAIN)
    sel0 = S0["sel"]
    if np.sum(S0["w"][sel0] * (S0["tau"][sel0]) ** 2) < 1e-12:
        return dict(country=c, nboot_ok=0)
    blk = [np.where(sel0 & (LV >= lo) & (LV <= hi))[0] for lo, hi in BLOCKS]
    blk = [b for b in blk if len(b)]
    rows = []
    for b in range(NBOOT):
        S = setup(c, **MAIN, d51=S0["M"]["d51"] * np.exp(rng.normal(0, 0.03)),
                  d95=S0["M"]["d95"] * np.exp(rng.normal(0, 0.03)), mscale=np.exp(rng.normal(0, 0.03)))
        pick = np.concatenate([blk[i] for i in rng.integers(0, len(blk), len(blk))])
        try:
            r, _ = fit_all(S["D"], S["z"][pick], S["tau"][pick], S["w"][pick], lc_slope=S["sl"][pick])
            rows.append({k: r.get(k, np.nan) for k in BKEYS})
        except Exception:
            pass
    df = pd.DataFrame(rows)
    df["dLoss_RG_CR"] = df.lossX_RG - df.lossX_CR
    q = dict(country=c, nboot_ok=len(df))
    for k in df.columns:
        v = df[k].replace([np.inf, -np.inf], np.nan)
        q[f"{k}_lo"], q[f"{k}_hi"] = float(v.quantile(0.025)), float(v.quantile(0.975))
    q["share_RG_beats_CR"] = float(np.mean(df.lossX_RG < df.lossX_CR))
    return q


# ------------------------------------------------------------------ distribution-mismatch placebo
def run_placebo(c):
    Sc = setup(c, **MAIN)
    tau, selc = Sc["tau"], Sc["sel"]
    if np.sum(Sc["w"][selc] * tau[selc] ** 2) < 1e-12:
        return []
    out = []
    for j in COUNTRIES:
        Sj = setup(j, **MAIN)
        D = Sj["D"]
        z = LV[selc] / 100 * D.mean()
        for rule in ("own_density", "uniform", "fixed_schedule_density"):
            if rule == "own_density":
                w = D.pdf(z)
            elif rule == "uniform":
                w = np.ones_like(z)
            else:
                w = Sc["w"][selc]
            r, _ = fit_all(D, z, tau[selc], w, lc_slope=Sc["sl"][selc])
            out.append(dict(schedule=c, dist=j, rule=rule, rmseT_RG=r.get("rmseT_RG"), lossX_RG=r.get("lossX_RG"),
                            e_RG=r.get("e_RG")))
    return out


# ------------------------------------------------------------------ pooled shape
POOL_SPECS = {"main": {}, "gross_npmtr": dict(base="GROSS"), "dagum": dict(dist="dagum"),
              "lognormal": dict(dist="ln"), "range67_200": dict(lrange=(67, 200)), "couple2kids": dict(hh="C_C2")}
LAM = np.round(np.linspace(0, 1, 101), 3)


def pooled_country(args):
    c, spec = args
    kw = dict(MAIN); kw.update(POOL_SPECS[spec])
    S = setup(c, **kw)
    if S is None:
        return None
    sel = S["sel"]
    z, tau = S["z"][sel], S["tau"][sel]
    w = S["w"][sel] / S["w"][sel].sum()
    al = S["D"].alpha(z) if S["sl"] is None else S["D"].alpha(z) / S["sl"][sel]
    x = tau / (1 - tau)
    sx = np.sum(w * x * x)
    if sx < 1e-10:
        return None
    pw = fit_power(S["D"], z, al, x, w)
    A = 1 - Gbar_rg(S["D"], z)
    def L(P):
        return fit_onepar(P / al, x, w)[1] / sx
    mix = {nm: np.array([L((1 - l) * A + l * X) for l in LAM])
           for nm, X in (("MPM", 1 - Gbar_mpm(S["D"], z)), ("SRC", 1 - Gbar_src(S["D"], z)))}
    r, _ = fit_all(S["D"], z, tau, w, lc_slope=None if S["sl"] is None else S["sl"][sel])
    other = {m: r.get(f"lossX_{m}", np.nan) for m in ("RG", "RGK", "CR", "CG", "LL", "POW", "MIXMPM", "MIXSRC", "RGF05", "RGF10")}
    return dict(country=c, nu=pw["profile"] / sx, MPM=mix["MPM"], SRC=mix["SRC"], other=other)


def pooled_summary(rows, tag):
    rng = np.random.default_rng(7)
    res = {"tag": tag, "n": len(rows)}
    P = np.array([r["nu"] for r in rows])
    fin = np.all(np.isfinite(P), axis=0)
    res["nu_max_common"] = float(NU_GRID[fin].max())
    tot = np.where(fin, P.sum(0), np.inf)
    i = int(np.argmin(tot))
    res["nu_hat"] = float(NU_GRID[i]); res["nu_loss_min"] = float(tot[i] / len(rows))
    res["nu_at_bound"] = bool(i == np.where(fin)[0].max() or i == np.where(fin)[0].min())
    res["nu_loss_at_1"] = float(tot[np.argmin(np.abs(NU_GRID - 1))] / len(rows))
    res["nu_loss_at_0"] = float(np.nan)  # nu = 0 is the constant-Gbar=1 laissez-faire: degenerate
    near = NU_GRID[fin & (tot <= 1.05 * tot[i])]
    res["nu_set5_lo"], res["nu_set5_hi"] = float(near.min()), float(near.max())
    bs = []
    for _ in range(NBP):
        idx = rng.integers(0, len(rows), len(rows))
        tb = np.where(fin, P[idx].sum(0), np.inf)
        bs.append(NU_GRID[int(np.argmin(tb))])
    res["nu_lo"], res["nu_hi"] = float(np.quantile(bs, .025)), float(np.quantile(bs, .975))
    res["nu_profile"] = (tot / len(rows)).tolist()
    for fam in ("MPM", "SRC"):
        Lm = np.array([r[fam] for r in rows]); t = Lm.sum(0)
        j = int(np.argmin(t))
        res[f"{fam}_hat"] = float(LAM[j]); res[f"{fam}_loss_min"] = float(t[j] / len(rows))
        bs = [LAM[int(np.argmin(Lm[rng.integers(0, len(rows), len(rows))].sum(0)))] for _ in range(NBP)]
        res[f"{fam}_lo"], res[f"{fam}_hi"] = float(np.quantile(bs, .025)), float(np.quantile(bs, .975))
    for m in rows[0]["other"]:
        res[f"meanloss_{m}"] = float(np.nanmean([r["other"][m] for r in rows]))
    return res


# ------------------------------------------------------------------ panel (within-country, Gini only)
def panel_task(args):
    c, yr = args
    p = pit[(pit.REF_AREA == c) & (pit.TIME_PERIOD == yr) & (pit.MEASURE == "TW")]
    if len(p) < 4:
        return None
    p = p.set_index("INCOME_PRINCIPAL").OBS_VALUE
    Ls = np.array([67, 100, 133, 167])
    t = np.array([p.get(f"AW{l}", np.nan) for l in Ls]) / 100
    if not np.all(np.isfinite(t)):
        return None
    m = mom[(mom.REF_AREA == c) & mom.d51.notna() & mom.d95.notna()]
    m = m.assign(dy=(m.TIME_PERIOD - yr).abs()).sort_values(["dy", "TIME_PERIOD"])
    if len(m) == 0 or m.iloc[0].dy > 2:
        return None
    D, _, _ = make_dist("sm", m.iloc[0].d51, m.iloc[0].d95)
    z = Ls / 100 * D.mean()
    sel = t < 0.99
    r, _ = fit_all(D, z[sel], t[sel], D.pdf(z[sel]))
    return dict(country=c, year=yr, dist_year=int(m.iloc[0].TIME_PERIOD), e_RG=r.get("e_RG", np.nan),
                lossX_RG=r.get("lossX_RG", np.nan), lossX_CR=r.get("lossX_CR", np.nan),
                lam_MIXMPM=r.get("lam_MIXMPM", np.nan), tw67=t[0], tw167=t[3])


# ------------------------------------------------------------------ OLS helpers
def ols(y, X, cluster=None):
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    if cluster is None:
        hd = np.einsum("ij,jk,ik->i", X, XtXi, X)
        S = (X * (u / (1 - hd))[:, None]).T @ (X * (u / (1 - hd))[:, None])
        V = XtXi @ S @ XtXi
    else:
        cl = pd.factorize(cluster)[0]; G = cl.max() + 1
        S = np.zeros((k, k))
        for g in range(G):
            s = X[cl == g].T @ u[cl == g]; S += np.outer(s, s)
        V = G / (G - 1) * (n - 1) / (n - k) * XtXi @ S @ XtXi
    se = np.sqrt(np.diag(V))
    return b, se, 1 - (u @ u) / np.sum((y - y.mean()) ** 2), u


def freedman_lane(y, X, j, rng, B):
    """Freedman-Lane permutation p-value for H0: beta_j = 0 (t statistic, HC3)."""
    b, se, _, _ = ols(y, X)
    t_obs = b[j] / se[j]
    Xr = np.delete(X, j, axis=1)
    br = np.linalg.lstsq(Xr, y, rcond=None)[0]
    fit, res = Xr @ br, y - Xr @ br
    cnt = 0
    for _ in range(B):
        yb = fit + rng.permutation(res)
        bb, sb, _, _ = ols(yb, X)
        cnt += abs(bb[j] / sb[j]) >= abs(t_obs) - 1e-12
    return (cnt + 1) / (B + 1)


def joint_row_perm(y, X, cols, rng, B):
    """Permute the covariate block jointly (rows intact) across countries: global test
    that all coefficients in 'cols' are zero (F-type statistic = R^2)."""
    b, _, r2, _ = ols(y, X)
    cnt = 0
    for _ in range(B):
        Xp = X.copy(); perm = rng.permutation(len(y)); Xp[:, cols] = X[perm][:, cols]
        cnt += ols(y, Xp)[2] >= r2 - 1e-12
    return (cnt + 1) / (B + 1)


if __name__ == "__main__":
    log("countries", len(COUNTRIES))
    meta = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                countries=COUNTRIES, nboot=NBOOT, nperm=NPERM, nboot_pool=NBP, seed=SEED, main=dict(MAIN, lrange=list(MAIN["lrange"])))
    with Pool(NPROC) as pool:
        res = pool.map(run_variant, [(c, v) for v in VARIANTS for c in COUNTRIES])
        V = pd.DataFrame([r for r, _ in res if r is not None])
        V.to_csv(f"{OUT}/estimates_variants.csv", index=False)
        np.savez_compressed(f"{OUT}/pow_profiles.npz", nu_grid=NU_GRID,
                            **{f"{r['variant']}__{r['country']}": p for r, p in res if r is not None and p is not None})
        log("variants", V.shape)
        H = pool.map(run_holdout, [(c, v) for v in ("main", "gross_npmtr", "dagum") for c in COUNTRIES])
        pd.DataFrame([r for x in H for r in x]).to_csv(f"{OUT}/holdout.csv", index=False); log("holdout")
        E = pool.map(run_egrad, COUNTRIES)
        pd.DataFrame([r for x in E for r in x]).to_csv(f"{OUT}/elasticity_gradient.csv", index=False); log("egrad")
        BO = pd.DataFrame(pool.map(run_boot, COUNTRIES)); BO.to_csv(f"{OUT}/sensitivity_intervals.csv", index=False); log("boot")
        PL = pool.map(run_placebo, COUNTRIES)
        pd.DataFrame([r for x in PL for r in x]).to_csv(f"{OUT}/placebo.csv", index=False); log("placebo")
        pooled = []
        for spec in POOL_SPECS:
            rows = [r for r in pool.map(pooled_country, [(c, spec) for c in COUNTRIES]) if r is not None]
            s = pooled_summary(rows, spec); pooled.append(s)
            log("pooled", spec, s["nu_hat"], s["nu_lo"], s["nu_hi"], s["MPM_hat"], s["SRC_hat"])
            if spec == "main":
                rows2 = [r for r in rows if r["country"] not in ("CHL", "COL", "CRI", "MEX")]
                s2 = pooled_summary(rows2, "main_noLatAm"); pooled.append(s2)
                rows3 = [r for r in rows if r["country"] not in ("ESP", "PRT", "TUR")]
                s3 = pooled_summary(rows3, "main_noESP_PRT_TUR"); pooled.append(s3)
        json.dump(pooled, open(f"{OUT}/pooled_shape.json", "w"), indent=1)
        PN = pd.DataFrame([r for r in pool.map(panel_task, [(c, y) for c in COUNTRIES for y in range(2000, 2026)]) if r is not None])
        PN.to_csv(f"{OUT}/panel_estimates.csv", index=False); log("panel", PN.shape)

    # ------------------------------------------------ distribution fits table
    fits = []
    for c in COUNTRIES:
        M = moments(c)
        row = dict(country=c, year=M["year"], d51=M["d51"], d95=M["d95"], m_obs=M["m_obs"], lp_obs=M["lp"], hp_obs=M["hp"])
        for kind in ("sm", "dagum", "ln"):
            D, err, bd = make_dist(kind, M["d51"], M["d95"])
            row.update({f"{kind}_p{i}": v for i, v in enumerate(D.params)})
            row.update({f"{kind}_err": err, f"{kind}_bound": bd, f"{kind}_mean": D.mean(),
                        f"{kind}_lp": 100 * float(D.cdf(2 / 3)), f"{kind}_hp": 100 * float(D.sf(1.5)),
                        f"{kind}_d1": float(D.quantile(0.1)), f"{kind}_d9": float(D.quantile(0.9)),
                        f"{kind}_wbottom10": float(np.ravel(D.lower_moment(-1.0, float(D.quantile(0.1))))[0] / D.moment(-1.0)),
                        f"{kind}_tail_alpha": (D.params[0] * D.params[2] if kind == "sm" else D.params[0] if kind == "dagum" else np.nan)})
        fits.append(row)
    FT = pd.DataFrame(fits); FT.to_csv(f"{OUT}/distribution_fits.csv", index=False)
    repd = dict(a=float(FT.sm_p0.median()), q=float(FT.sm_p2.median()), d51=float(FT.d51.median()), d95=float(FT.d95.median()))
    json.dump(repd, open(f"{OUT}/representative_distribution.json", "w"), indent=1)

    # ------------------------------------------------ top-rate check (consistent: PIT + employee SSC, gross base)
    tp = top[(top.MEASURE.isin(["PIT_SSC_R_TH", "TS_PIT_TH"])) & (top.TIME_PERIOD == 2025)]
    tp = tp.pivot_table(index="REF_AREA", columns="MEASURE", values="OBS_VALUE")
    G0 = V[V.variant == "gross_npmtr"].set_index("country")
    rows = []
    for c in COUNTRIES:
        if c not in tp.index or not np.isfinite(tp.loc[c].get("PIT_SSC_R_TH", np.nan)):
            continue
        M = moments(c); D, _, _ = make_dist("sm", M["d51"], M["d95"])
        thr = float(tp.loc[c, "TS_PIT_TH"]); tt = float(tp.loc[c, "PIT_SSC_R_TH"]) / 100
        if not (np.isfinite(thr) and thr > 0):
            rows.append(dict(country=c, thr_AW=thr, tau_top=tt, alpha="none", note="no positive top threshold (flat schedule)"))
            continue
        zt = thr * D.mean()
        Grg = float(Gbar_rg(D, np.array([zt]))[0])
        a_loc = float(D.alpha(np.array([zt]))[0])
        eg = float(G0.loc[c, "e_RG"]) if c in G0.index else np.nan
        for a_lab, a_top in (("local", a_loc), ("1.5", 1.5), ("2.0", 2.0), ("2.5", 2.5)):
            for e_lab, e in (("e025", 0.25), ("eRG_gross", eg)):
                den = 1 - Grg + e * a_top if np.isfinite(e) else np.nan
                tr = (1 - Grg) / den if (np.isfinite(den) and den > 0) else np.nan
                rows.append(dict(country=c, thr_AW=thr, tau_top=tt, alpha=a_lab, alpha_val=a_top, e_lab=e_lab, e=e,
                                 G_RG_at_thr=Grg, tau_RG=tr, thr_below_AW=thr < 1.0))
    pd.DataFrame(rows).to_csv(f"{OUT}/top_rate_check.csv", index=False)

    # ------------------------------------------------ covariates
    vd = vd.sort_values(["country_text_id", "year"])
    vd["gdp_ff"] = vd.groupby("country_text_id").e_gdppc.ffill()
    cov = []
    for c in COUNTRIES:
        v = vd[(vd.country_text_id == c) & (vd.year <= 2025)]
        last = v.dropna(subset=["v2elparlel_ff"]).iloc[-1]
        g = gini[(gini.REF_AREA == c) & (gini.MEASURE == "INC_MRKT_GINI")].sort_values(["TIME_PERIOD", "METHODOLOGY"])
        g12 = g[g.METHODOLOGY == "METH2012"]; gg = g12 if len(g12) else g
        trans = int((v.v2elparlel_ff.dropna().diff().fillna(0)[v.year >= 2000] != 0).sum())
        cov.append(dict(country=c, elsys=int(last.v2elparlel_ff), gini_mkt=float(gg.iloc[-1].OBS_VALUE) if len(gg) else np.nan,
                        gini_year=int(gg.iloc[-1].TIME_PERIOD) if len(gg) else np.nan,
                        lgdp=float(np.log(v.dropna(subset=["gdp_ff"]).iloc[-1].gdp_ff)) if v.gdp_ff.notna().any() else np.nan,
                        elsys_changes_2000_2025=trans))
    COV = pd.DataFrame(cov)
    COV["maj"] = (COV.elsys == 0).astype(int); COV["mixed"] = (COV.elsys == 2).astype(int)
    COV.to_csv(f"{OUT}/covariates.csv", index=False)

    # ------------------------------------------------ exploratory cross-section regressions
    base = V[V.variant == "main"].set_index("country")
    X0 = base.join(COV.set_index("country"))
    X0["log_e_RG"] = np.log(X0.e_RG.where((X0.e_RG > 0) & np.isfinite(X0.e_RG)))
    X0["nu_bound"] = (X0.at_lower_POW.astype(bool) | X0.at_upper_POW.astype(bool))
    rng = np.random.default_rng(SEED)
    specs = {"A_maj_mixed": ["maj", "mixed"], "B_gini": ["gini_mkt"], "C_full": ["maj", "mixed", "gini_mkt"]}
    samples = {"all": X0.index, "nu_interior": X0.index[~X0.nu_bound.fillna(True)]}
    regrows = []
    for yv in ["nu_POW", "log_e_RG", "lam_MIXMPM"]:
        for smp, idx in samples.items():
            for sn, xs in specs.items():
                d = X0.loc[idx, [yv] + xs].replace([np.inf, -np.inf], np.nan).dropna()
                if len(d) < 10:
                    continue
                X = np.column_stack([np.ones(len(d))] + [d[x].values for x in xs])
                yy = d[yv].values
                b, se, r2, _ = ols(yy, X)
                pj = joint_row_perm(yy, X, list(range(1, X.shape[1])), rng, NPERM)
                for j, xn in enumerate(xs, start=1):
                    pfl = freedman_lane(yy, X, j, rng, NPERM)
                    loo = [ols(np.delete(yy, i), np.delete(X, i, axis=0))[0][j] for i in range(len(yy))]
                    rs = stats.spearmanr(d[xn].values, yy).correlation if len(xs) == 1 else np.nan
                    regrows.append(dict(outcome=yv, sample=smp, spec=sn, term=xn, coef=b[j], se_hc3=se[j], p_hc3=float(2 * stats.t.sf(abs(b[j] / se[j]), len(d) - X.shape[1])),
                                        p_freedman_lane=pfl, p_joint_rows=pj, loo_min=float(np.min(loo)), loo_max=float(np.max(loo)),
                                        spearman=rs, n=len(d), r2=r2))
    # panel: Gini within-country only (electoral system essentially time-invariant)
    gp = gini[gini.MEASURE == "INC_MRKT_GINI"].sort_values("METHODOLOGY").drop_duplicates(["REF_AREA", "TIME_PERIOD"], keep="last")
    gp = gp.rename(columns={"REF_AREA": "country", "TIME_PERIOD": "year", "OBS_VALUE": "gini_mkt"})[["country", "year", "gini_mkt"]]
    PN = PN.merge(gp, on=["country", "year"], how="left")
    PN["log_e_RG"] = np.log(PN.e_RG.where((PN.e_RG > 0) & np.isfinite(PN.e_RG)))
    PN.to_csv(f"{OUT}/panel_estimates_merged.csv", index=False)
    for yv in ["log_e_RG", "lam_MIXMPM"]:
        d = PN[[yv, "country", "year", "gini_mkt"]].replace([np.inf, -np.inf], np.nan).dropna()
        yrs = pd.get_dummies(d.year, prefix="y", drop_first=True).astype(float)
        cd = pd.get_dummies(d.country, prefix="c", drop_first=True).astype(float)
        X = np.column_stack([np.ones(len(d)), d.gini_mkt.values, yrs.values, cd.values])
        b, se, r2, _ = ols(d[yv].values, X, cluster=d.country.values)
        regrows.append(dict(outcome=yv, sample="panel_country_year_FE", spec="gini_only", term="gini_mkt", coef=b[1],
                            se_cluster=se[1], n=len(d), n_countries=d.country.nunique(), r2=r2))
    pd.DataFrame(regrows).to_csv(f"{OUT}/regressions.csv", index=False)
    meta["runtime_s"] = time.time() - t0
    json.dump(meta, open(f"{OUT}/run_meta.json", "w"), indent=1)
    log("ALL DONE")
