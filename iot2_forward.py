"""Forward problem: best nonlinear tax schedules found by a vote-maximising
designer whose electorate votes with the relative-gain logistic rule

    Pr(type i votes for A) = sigma( s * (u_A(i) - u_B(i)) / z0(i) ),

z0 = earnings under the rival (status-quo) schedule B.  Stylised economy: Singh-Maddala
skills with the median OECD shape, quasi-linear iso-elastic utility (e = 0.25), 13-bracket
piecewise-linear schedule, revenue rebated as a demogrant (pure redistribution).

The computation uses equal search effort (multistart L-BFGS-B + differential evolution for
every s > 0), optional feasibility constraints (consumption >= 0 for all types; demogrant
>= 0), bound sensitivity (lower rate bound -0.3/-0.6/-0.9), bunching and bound-hit
diagnostics, absolute-gain runs at finite s.

usage: python3 iot2_forward.py <representative_distribution.json> <out_dir>
"""
import os, sys, json, time
import numpy as np, pandas as pd
from scipy import optimize
from multiprocessing import Pool

REP, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(OUT, exist_ok=True)
NPROC = int(os.environ.get("NPROC", "32"))
E = float(os.environ.get("ELAST", "0.25"))
N = 4000
rep = json.load(open(REP))
a, q = rep["a"], rep["q"]
u_ = (np.arange(N) + 0.5) / N
w = ((1 - u_) ** (-1 / q) - 1) ** (1 / a)
w = w / w.mean()                 # laissez-faire mean earnings = 1
PK = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
KN = np.concatenate([[0.0], np.quantile(w, PK), [np.inf]])
J = len(KN) - 1
HI = 0.9
PEN = 50.0


def T_of(z, tau):
    base = np.concatenate([[0.0], np.cumsum(tau[:-1] * np.diff(KN[:-1]))])
    j = np.clip(np.searchsorted(KN, z, side="right") - 1, 0, J - 1)
    return base[j] + tau[j] * (z - KN[j])


def respond(tau):
    lo, hi = KN[:-1], np.minimum(KN[1:], 1e6)
    zc = w[:, None] * (1 - tau[None, :]).clip(1e-6) ** E
    zc = np.clip(zc, lo[None, :], hi[None, :])
    Tc = T_of(zc.ravel(), tau).reshape(zc.shape)
    vc = zc - Tc - w[:, None] / (1 + 1 / E) * (zc / w[:, None]) ** (1 + 1 / E)
    k = np.argmax(vc, axis=1)
    return zc[np.arange(N), k], vc[np.arange(N), k]


def evaluate(tau):
    z, v = respond(tau)
    G = float(np.mean(T_of(z, tau)))
    c = z - T_of(z, tau) + G
    return z, v + G, G, c


def sig(x):
    return 0.5 * (1 + np.tanh(0.5 * x))


def objective(tau, s, uB, z0, mode, cons):
    _, uA, G, c = evaluate(tau)
    d = uA - uB
    ref = z0 if mode == "relative" else np.full_like(z0, z0.mean())
    f = -float(np.mean(d / ref)) if s == 0 else -float(np.mean(sig(s * d / ref)))
    if cons in ("c_nonneg", "c_and_G_nonneg"):
        f += PEN * max(0.0, -float(c.min()))
    if cons in ("G_nonneg", "c_and_G_nonneg"):
        f += PEN * max(0.0, -G)
    return f


def solve(s, uB, z0, starts, mode, cons, lo, seed):
    rng = np.random.default_rng(seed)
    bnds = [(lo, HI)] * J
    cands = [np.clip(x, lo, HI) for x in starts] + [rng.uniform(max(lo, -0.2), 0.7, J) for _ in range(10)]
    best = None
    for x0 in cands:
        r = optimize.minimize(objective, x0, args=(s, uB, z0, mode, cons), method="L-BFGS-B", bounds=bnds,
                              options=dict(maxiter=400, eps=1e-5))
        if best is None or r.fun < best.fun:
            best = r
    used_de = False
    if s > 0:
        used_de = True
        r = optimize.differential_evolution(objective, bnds, args=(s, uB, z0, mode, cons), seed=seed, maxiter=300,
                                            popsize=20, tol=1e-8, polish=True, init="latinhypercube",
                                            x0=np.clip(np.asarray(best.x), lo + 1e-9, HI - 1e-9))
        if r.fun < best.fun:
            best = r
    return np.asarray(best.x), float(best.fun), used_de


def summarise(tag, s, tau, uB, z0, mode, cons, lo, used_de):
    zA, uA, G, c = evaluate(tau)
    d = uA - uB
    ref = z0 if mode == "relative" else np.full_like(z0, z0.mean())
    dR = d / ref
    dec = np.minimum((np.arange(N) * 10) // N, 9)
    knots = KN[1:-1]
    bunch = np.isclose(zA[:, None], knots[None, :], rtol=1e-9, atol=1e-12).any(axis=1)
    row = dict(tag=tag, s=s, mode=mode, cons=cons, lo=lo, de=used_de, G=G, G_over_meanz=G / float(np.mean(zA)),
               mean_z=float(np.mean(zA)), vote=float(np.mean(sig(s * dR))) if s > 0 else np.nan,
               lin_obj=float(np.mean(dR)), share_gain=float(np.mean(d > 0)), min_c=float(c.min()),
               share_c_neg=float(np.mean(c < 0)), bunch_share=float(np.mean(bunch)),
               n_at_lo=int(np.sum(np.isclose(tau, lo, atol=1e-4))), n_at_hi=int(np.sum(np.isclose(tau, HI, atol=1e-4))))
    for j in range(J):
        row[f"tau{j}"] = float(tau[j])
    for k in range(10):
        row[f"gain_share_d{k+1}"] = float(np.mean(d[dec == k] > 0))
        row[f"dR_d{k+1}"] = float(np.mean(dR[dec == k]))
    return row


def rival(name):
    if name == "LF":
        tau = np.zeros(J)
    elif name == "FLAT40":
        tau = np.full(J, 0.40)
    elif name == "RGEQ":
        tau = np.array(json.load(open(f"{OUT}/rg_stationary.json"))["tau"])
    zB, uB, _, _ = evaluate(tau)
    return tau, zB, uB


def rg_stationary():
    """Fixed point of the linear (s -> 0) relative-gain objective with z0 = own earnings."""
    z0 = w.copy(); tau = np.full(J, 0.3); hist = []
    for it in range(10):
        tau_new, f, _ = solve(0, np.zeros(N), z0, [tau], "relative", "none", -0.6, it)
        zA, _, _, _ = evaluate(tau_new)
        chg = float(np.max(np.abs(tau_new - tau))); hist.append(chg)
        tau, z0 = tau_new, zA
        if chg < 2e-3 and it > 1:
            break
    return tau, hist


SGRID = [0, 1.4, 5, 15, 50, 150, 500]


def task(args):
    try:
        return _task(args)
    except Exception as ex:
        rname, s, mode, cons, lo = args
        return dict(rival=rname, s=s, mode=mode, cons=cons, lo=lo, error=repr(ex))


def _task(args):
    rname, s, mode, cons, lo = args
    t0 = time.time()
    tauB, zB, uB = rival(rname)
    starts = [tauB, np.full(J, 0.3), np.array(json.load(open(f"{OUT}/rg_stationary.json"))["tau"])]
    tau, f, de = solve(s, uB, zB, starts, mode, cons, lo, seed=int(s * 10) + len(rname) + int(-lo * 10))
    row = summarise(rname, s, tau, uB, zB, mode, cons, lo, de)
    row.update(rival=rname, secs=time.time() - t0)
    return row


if __name__ == "__main__":
    t0 = time.time()
    tau_rg, hist = rg_stationary()
    zR, _, GR, cR = evaluate(tau_rg)
    json.dump(dict(tau=tau_rg.tolist(), hist=hist, knots=KN[1:-1].tolist(), elasticity=E, a=a, q=q, G=GR,
                   mean_z=float(zR.mean()), min_c=float(cR.min()),
                   bunch_share=float(np.mean(np.isclose(zR[:, None], KN[1:-1][None, :]).any(axis=1)))),
              open(f"{OUT}/rg_stationary.json", "w"), indent=1)
    print("RG stationary", np.round(tau_rg, 3), hist, flush=True)
    tasks = [(r, s, "relative", cons, -0.6) for r in ("LF", "FLAT40", "RGEQ") for s in SGRID for cons in ("none", "c_nonneg")]
    tasks += [("RGEQ", s, "relative", "c_nonneg", lo) for s in SGRID[1:] for lo in (-0.3, -0.9)]
    tasks += [("RGEQ", s, "relative", "c_and_G_nonneg", -0.6) for s in SGRID[1:]]
    tasks += [(r, s, "absolute", "none", -0.6) for r in ("LF", "FLAT40") for s in (0, 1.4, 5, 15, 50)]
    tasks += [(r, s, "absolute", "c_nonneg", -0.6) for r in ("LF", "FLAT40") for s in (1.4, 5, 15, 50)]
    print("tasks", len(tasks), flush=True)
    with Pool(min(NPROC, len(tasks))) as pool:
        rows = pool.map(task, tasks, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/forward_results.csv", index=False)
    json.dump(dict(knots=KN[1:-1].tolist(), pk=PK, N=N, elasticity=E, a=a, q=q, penalty=PEN, hi=HI),
              open(f"{OUT}/forward_meta.json", "w"), indent=1)
    print(df[["rival", "s", "mode", "cons", "lo", "vote", "G", "min_c", "bunch_share", "n_at_lo"]].round(4).to_string(), flush=True)
    print("done", time.time() - t0)
