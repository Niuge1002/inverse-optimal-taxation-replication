"""Collect every number quoted in the revised manuscript into numbers.json.
usage: python build_numbers2.py <results_dir> <out_json>
results_dir contains empirical/, forward/, calibration/ from run_all.sh."""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

RES, OUTJ = sys.argv[1], sys.argv[2]
E = os.path.join(RES, "empirical")
N = {}
V = pd.read_csv(f"{E}/estimates_variants.csv")
H = pd.read_csv(f"{E}/holdout.csv")
P = {p["tag"]: p for p in json.load(open(f"{E}/pooled_shape.json"))}
PL = pd.read_csv(f"{E}/placebo.csv")
EG = pd.read_csv(f"{E}/elasticity_gradient.csv")
SI = pd.read_csv(f"{E}/sensitivity_intervals.csv")
R = pd.read_csv(f"{E}/regressions.csv")
TR = pd.read_csv(f"{E}/top_rate_check.csv")
FT = pd.read_csv(f"{E}/distribution_fits.csv")
COV = pd.read_csv(f"{E}/covariates.csv")
pct = lambda x: 100 * float(x)

m = V[(V.variant == "main")]
N["n_countries"] = int(len(m))
md = m[m.degenerate == 0]
N["n_nondeg"] = int(len(md))
N["degenerate"] = m.loc[m.degenerate == 1, "country"].tolist()
N["excluded_points"] = sorted(set(";".join(m.excluded_L.dropna().astype(str)).split(";")) - {""})
MODELS = ["ZERO", "RG", "RGK", "RGF05", "RGF10", "CR", "CG", "LL", "POW", "MIXMPM", "MIXSRC", "RG_e025"]
for v in V.variant.unique():
    d = V[(V.variant == v) & (V.degenerate == 0)]
    for mo in MODELS:
        if f"rmseT_{mo}" in d:
            N[f"{v}_med_rmse_{mo}"] = pct(d[f"rmseT_{mo}"].median())
            N[f"{v}_q25_rmse_{mo}"] = pct(d[f"rmseT_{mo}"].quantile(.25))
            N[f"{v}_q75_rmse_{mo}"] = pct(d[f"rmseT_{mo}"].quantile(.75))
    for a_, b_ in (("RG", "CR"), ("RG", "CG"), ("RG", "LL"), ("POW", "LL"), ("RGK", "LL"), ("MIXSRC", "LL"), ("RG", "RGK")):
        N[f"{v}_n_{a_}_beats_{b_}"] = int((d[f"lossX_{a_}"] < d[f"lossX_{b_}"]).sum())
    N[f"{v}_n_RG_beats_CR_tau"] = int((d.rmseT_RG < d.rmseT_CR).sum())
    N[f"{v}_e_med"] = float(d.e_RG.median()); N[f"{v}_e_q25"] = float(d.e_RG.quantile(.25)); N[f"{v}_e_q75"] = float(d.e_RG.quantile(.75))
    N[f"{v}_n"] = int(len(d))
    N[f"{v}_meanloss_RG"] = float(d.lossX_RG.mean()); N[f"{v}_meanloss_CR"] = float(d.lossX_CR.mean())
# main-variant details
N["e_in_01_08"] = int(md.e_RG.between(0.1, 0.8).sum())
N["e_lt_01"] = md.loc[md.e_RG < 0.1, "country"].tolist()
N["e_gt_08"] = md.loc[md.e_RG > 0.8, "country"].tolist()
N["e_CHL"] = float(md.set_index("country").e_RG["CHL"])
N["corr_y_A_med"] = float(md.corr_y_A.median())
N["n_Gneg_eRG"] = int((md.adm_RG_n_G_neg > 0).sum()); N["pts_Gneg_eRG"] = int(md.adm_RG_n_G_neg.sum())
N["countries_Gneg_eRG"] = md.loc[md.adm_RG_n_G_neg > 0, "country"].tolist()
N["n_Gneg_e025"] = int((md.adm_e025_n_G_neg > 0).sum()); N["pts_Gneg_e025"] = int(md.adm_e025_n_G_neg.sum())
N["gneg_share_med"] = pct(md.adm_RG_share_g_neg.median()); N["gneg_share_max"] = pct(md.adm_RG_share_g_neg.max())
N["n_gneg_gt5"] = int((md.adm_RG_share_g_neg > 0.05).sum())
N["n_lamU_neg"] = int((md.lamU_MIXMPM < 0).sum())
N["n_lamMPM_0"] = int(md.lam_at_lower_MIXMPM.sum()); N["lamMPM_med"] = float(md.lam_MIXMPM.median())
N["n_lamSRC_0"] = int(md.lam_at_lower_MIXSRC.sum()); N["n_lamSRC_1"] = int(md.lam_at_upper_MIXSRC.sum()); N["lamSRC_med"] = float(md.lam_MIXSRC.median())
nb = md[(md.at_lower_POW) | (md.at_upper_POW)]
N["nu_bound_countries"] = nb.country.tolist()
N["nu_med"] = float(md.nu_POW.median())
N["fit_bound_countries"] = md.loc[md.fit_at_bound, "country"].tolist()
fm = md.set_index("country")
for c in ("ESP", "PRT", "TUR", "FRA", "USA", "GBR", "DEU", "SWE", "CHL"):
    N[f"rmse_RG_{c}"] = pct(fm.rmseT_RG[c]); N[f"rmse_CR_{c}"] = pct(fm.rmseT_CR[c]); N[f"e_{c}"] = float(fm.e_RG[c])
# dagum exact-fit subset
dg = V[(V.variant == "dagum") & (V.degenerate == 0)]
dx = dg[~dg.fit_at_bound]
N["dagum_n_exact"] = int(len(dx)); N["dagum_exact_med_RG"] = pct(dx.rmseT_RG.median()); N["dagum_exact_med_CR"] = pct(dx.rmseT_CR.median())
N["dagum_exact_RG_beats_CR"] = int((dx.lossX_RG < dx.lossX_CR).sum())
N["dagum_n_bound"] = int(dg.fit_at_bound.sum())
# distribution fits
N["sm_wbottom10_med"] = pct(FT.sm_wbottom10.median()); N["sm_wbottom10_min"] = pct(FT.sm_wbottom10.min()); N["sm_wbottom10_max"] = pct(FT.sm_wbottom10.max())
N["dist_year_min"] = int(FT.year.min()); N["dist_year_counts"] = FT.year.value_counts().sort_index().to_dict()
N["dist_year_old"] = FT.loc[FT.year < 2023, ["country", "year"]].values.tolist()
N["rep_a"] = float(FT.sm_p0.median()); N["rep_q"] = float(FT.sm_p2.median())
N["sm_err_ESP"] = float(FT.set_index("country").sm_err["ESP"]); N["sm_err_PRT"] = float(FT.set_index("country").sm_err["PRT"])
# hold-out
for v in H.variant.unique():
    for ho, g in H[H.variant == v].groupby("holdout"):
        for mo in ["ZERO", "RG", "RGK", "CR", "CG", "LL", "POW", "MIXMPM", "MIXSRC"]:
            N[f"ho_{v}_{ho}_{mo}"] = pct(g[mo].median())
        N[f"ho_{v}_{ho}_RGbeatsCR"] = int((g.RG < g.CR).sum()); N[f"ho_{v}_{ho}_n"] = int(len(g))
        N[f"ho_{v}_{ho}_RGbeatsLL"] = int((g.RG < g.LL).sum())
    g = H[(H.variant == v) & H.holdout.str.startswith("lobo")]
    cv = g.groupby("country")[["RG", "CR", "LL", "POW", "RGK", "MIXSRC", "MIXMPM", "CG"]].mean()
    for mo in cv.columns:
        N[f"cv_{v}_{mo}"] = pct(cv[mo].median())
    N[f"cv_{v}_RGbeatsCR"] = int((cv.RG < cv.CR).sum()); N[f"cv_{v}_n"] = int(len(cv))
    N[f"cv_{v}_RG_sign_p"] = float(binomtest(int((cv.RG < cv.CR).sum()), len(cv), 0.5).pvalue)
# pooled
for t, p in P.items():
    for k in ("nu_hat", "nu_lo", "nu_hi", "nu_set5_lo", "nu_set5_hi", "nu_max_common", "MPM_hat", "MPM_lo", "MPM_hi", "SRC_hat", "SRC_lo", "SRC_hi",
              "nu_loss_min", "nu_loss_at_1", "meanloss_RG", "meanloss_CR", "meanloss_LL", "meanloss_POW", "meanloss_RGK", "meanloss_CG", "meanloss_MIXSRC"):
        N[f"pool_{t}_{k}"] = float(p[k])
    N[f"pool_{t}_nu_at_bound"] = bool(p["nu_at_bound"])
    N[f"pool_{t}_loss_increase_nu1"] = pct(p["nu_loss_at_1"] / p["nu_loss_min"] - 1)
# elasticity gradient
for k, g in EG.groupby("kappa"):
    N[f"egrad_{k:+.2f}_nu_med"] = float(g.nu.median()); N[f"egrad_{k:+.2f}_nu_q25"] = float(g.nu.quantile(.25)); N[f"egrad_{k:+.2f}_nu_q75"] = float(g.nu.quantile(.75))
    N[f"egrad_{k:+.2f}_lossPOW_med"] = float(g.lossX_POW.median())
# placebo
for rule, g in PL.groupby("rule"):
    own = g[g.schedule == g.dist].set_index("schedule").rmseT_RG
    oth = g[g.schedule != g.dist].groupby("schedule").rmseT_RG.median()
    rk = g.groupby("schedule").apply(lambda x: x.rmseT_RG.rank().loc[x.dist == x.schedule].iloc[0])
    w = int((own < oth).sum())
    N[f"plac_{rule}_wins"] = w; N[f"plac_{rule}_n"] = int(len(own)); N[f"plac_{rule}_p"] = float(binomtest(w, len(own), 0.5).pvalue)
    N[f"plac_{rule}_rank_med"] = float(rk.median())
# sensitivity intervals
s = SI[SI.nboot_ok > 0]
N["si_e_width_med"] = float((s.e_RG_hi - s.e_RG_lo).median())
N["si_nu_width_med"] = float((s.nu_POW_hi - s.nu_POW_lo).median())
N["si_RGbeatsCR_ge95"] = int((s.share_RG_beats_CR >= 0.95).sum()); N["si_RGbeatsCR_le05"] = int((s.share_RG_beats_CR <= 0.05).sum())
N["si_nboot"] = int(s.nboot_ok.median())
# top rates
t = TR[TR.alpha != "none"]
for (al, el), g in t.groupby(["alpha", "e_lab"]):
    N[f"top_{al}_{el}_obs_med"] = pct(g.tau_top.median()); N[f"top_{al}_{el}_rg_med"] = pct(g.tau_RG.median())
    N[f"top_{al}_{el}_n_lower"] = int((g.tau_top < g.tau_RG).sum()); N[f"top_{al}_{el}_n"] = int(g.tau_RG.notna().sum())
N["top_flat"] = TR.loc[TR.alpha == "none", "country"].tolist()
N["top_thr_below_AW"] = t.loc[t.thr_below_AW == True, "country"].unique().tolist()
# regressions
cs = R[R["sample"] == "all"].copy()
cs["p_holm"] = multipletests(cs.p_freedman_lane.values, method="holm")[1]
N["reg_n_tests_all"] = int(len(cs))
for _, r in R.iterrows():
    key = f"reg_{r['outcome']}_{r['sample']}_{r['spec']}_{r['term']}"
    for k in ("coef", "se_hc3", "p_hc3", "p_freedman_lane", "p_joint_rows", "loo_min", "loo_max", "se_cluster", "n"):
        if k in r and pd.notna(r[k]):
            N[f"{key}_{k}"] = float(r[k])
for _, r in cs.iterrows():
    N[f"reg_{r['outcome']}_all_{r['spec']}_{r['term']}_p_holm"] = float(r.p_holm)
N["n_maj"] = int((COV.elsys == 0).sum()); N["n_mixed"] = int((COV.elsys == 2).sum()); N["n_prop"] = int((COV.elsys == 1).sum())
N["elsys_changers"] = COV.loc[COV.elsys_changes_2000_2025 > 0, "country"].tolist()
# Gini association controlling for fitted earnings dispersion
X0 = md.set_index("country").join(COV.set_index("country"))
X0["ld91"] = np.log(X0.d51 * X0.d95)
d = X0[["nu_POW", "gini_mkt", "ld91"]].dropna()
res = sm.OLS(d.nu_POW, sm.add_constant(d[["gini_mkt", "ld91"]])).fit(cov_type="HC3")
N["reg_nu_gini_ctrl_d91_coef"] = float(res.params["gini_mkt"]); N["reg_nu_gini_ctrl_d91_p"] = float(res.pvalues["gini_mkt"])
N["corr_gini_d91"] = float(np.corrcoef(d.gini_mkt, d.ld91)[0, 1])
# panel
PN = pd.read_csv(f"{E}/panel_estimates_merged.csv")
N["panel_rows"] = int(len(PN)); N["panel_countries"] = int(PN.country.nunique())
# calibration scenarios
cal = json.load(open(os.path.join(RES, "calibration", "deltaR_scenarios.json")))
for hz, row in cal.items():
    for k, v in row.items():
        N[f"cal_{hz}_{k}"] = float(v)
# forward
F = os.path.join(RES, "forward")
if os.path.exists(f"{F}/forward_results.csv"):
    FR = pd.read_csv(f"{F}/forward_results.csv")
    eq = json.load(open(f"{F}/rg_stationary.json"))
    N["fwd_eq_tau"] = eq["tau"]; N["fwd_eq_G"] = eq["G"]; N["fwd_eq_mean_z"] = eq["mean_z"]; N["fwd_eq_min_c"] = eq["min_c"]
    N["fwd_eq_bunch"] = eq["bunch_share"]; N["fwd_eq_G_share"] = eq["G"] / eq["mean_z"]
    N["fwd_n_tasks"] = int(len(FR)); N["fwd_n_errors"] = int(FR["error"].notna().sum()) if "error" in FR else 0
    for _, r in FR.iterrows():
        key = f"fwd_{r.rival}_{r['mode']}_{r.cons}_{abs(r.lo):.1f}_{r.s:g}"
        for k in ("vote", "G", "min_c", "bunch_share", "gain_share_d1", "gain_share_d2", "G_over_meanz", "tau0", "tau1", "n_at_lo"):
            N[f"{key}_{k}"] = float(r[k])
    N["fwd_eq_tau_min"] = float(min(eq["tau"])); N["fwd_eq_tau_first"] = float(eq["tau"][0]); N["fwd_eq_tau_last"] = float(eq["tau"][-1])
json.dump(N, open(OUTJ, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("numbers:", len(N))
