"""
External validation on NSCLC-Radiomics (Lung1).

The transportable model uses the modalities both cohorts have: clinical variables (age, sex, T, N, histology;
Lung1 has no smoking status), CT radiomics and FMCIB deep CT features. Experts are tuned and fitted on ALL
NSCLC-Radiogenomics patients exactly as in fusion_v2.py (in-fold ranking, inner-CV k and ridge penalty), then
applied unchanged to Lung1. Overall survival only (Lung1 has no recurrence data).

Pre-specified analyses (fixed before looking at any Lung1 outcome):
  primary  B  per-cohort standardisation of features and expert outputs (label-free location-scale harmonisation)
  sens.    A  strict transfer: Lung1 standardised with NSCLC-Radiogenomics statistics
  sens.    C  as B, but candidate features restricted to those robust (ICC >= 0.75) in BOTH cohorts
Internal reference: the same three-modality model evaluated by 5-fold CV x 3 within NSCLC-Radiogenomics.

Outputs: <root>/runs/external_lung1/{summary.txt, metrics.csv, lung1_predictions.csv}
         <fig>/Fig6_external_validation.{pdf,tiff,png}

    python external_validation.py [--root "D:\\Lung Cancer\\data"] [--fig "D:\\Lung Cancer\\paper\\figures"]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import train  # noqa: E402
from baselines import cox_fit  # noqa: E402
from clinical_utility import YEAR, censor_surv, cidx, cox_binary, km, logrank, td_auc  # noqa: E402
from fusion_v2 import K_GRID, L2_GRID, fuse, oof_expert, sub  # noqa: E402
from make_figures import BLACK, BLUE, GREY, MM, ORANGE, panel, save, style  # noqa: E402

AQUA = "#00b894"
CLIN_EXT = ["age", "male", "t_stage", "n_stage", "adeno"]
MODS = ("clin", "ct", "deep")
LABEL = {"clin": "Clinical", "ct": "CT radiomics", "deep": "FMCIB deep CT", "fused": "Late fusion"}
COLOR = {"clin": GREY, "ct": BLUE, "deep": AQUA, "fused": BLACK}


# ------------------------------------------------------------------ data
def load_d1(root):
    d = train.load(os.path.join(root, "cohorts", "D1"))
    return {k: d[k] for k in ("clin", "ct_mu", "deep_mu") if k in d}


def lung1_clinical(path):
    c = pd.read_csv(path)
    pid = c["patientid"].astype(str)
    hist = c["histology"].astype(str).str.lower()
    out = pd.DataFrame({
        "PatientID": pid,
        "time_days": pd.to_numeric(c["survivaltime"], errors="coerce"),
        "event": pd.to_numeric(c["deadstatusevent"], errors="coerce"),
        "age": pd.to_numeric(c["age"], errors="coerce"),
        "male": c["gender"].astype(str).str.lower().eq("male").astype(float),
        # clinical TNM in Lung1 (T5 = Tx, N4 = Nx -> unknown)
        "t_stage": pd.to_numeric(c["clinicaltstage"], errors="coerce").where(lambda s: s <= 4),
        "n_stage": pd.to_numeric(c["clinicalnstage"], errors="coerce").where(lambda s: s <= 3),
        "adeno": np.where(c["histology"].isna() | hist.isin(["nan", "na", ""]), np.nan,
                          hist.str.contains("adeno").astype(float)),
        "stage": c["overallstage"].astype(str),
        "histology": c["histology"].astype(str),
    }).set_index("PatientID")
    out = out[(out["time_days"] > 0) & out["event"].notna()]
    out["event"] = out["event"].astype(int)
    return out


def load_lung1(root):
    feat = os.path.join(root, "features")
    d = {"clin": lung1_clinical(os.path.join(root, "raw", "omics",
                                             "clinical_nsclc_radiomics__nsclc_radiomics_clinical.csv"))}
    for m, stem in (("ct", "lung1_ct_v2"), ("deep", "lung1_fmcib")):
        # mean over the 11 extractions for ALL features (the *_mu file keeps only features robust in Lung1,
        # which would silently drop model features; robustness in Lung1 is used only in analysis C)
        raw = pd.read_parquet(os.path.join(feat, f"{stem}.parquet"))
        raw["PatientID"] = raw["PatientID"].astype(str)
        cols = [c for c in raw.columns if c not in ("PatientID", "rep")]
        mu = raw.groupby("PatientID")[cols].mean()
        d[f"{m}_mu"] = mu.replace([np.inf, -np.inf], np.nan)
    icc = {m: pd.read_csv(os.path.join(feat, f"{stem}_icc.csv"), index_col=0)["icc"]
           for m, stem in (("ct", "lung1_ct_v2"), ("deep", "lung1_fmcib"))}
    return d, icc


# ------------------------------------------------------------------ model
def design(prep, d, ids, own=False):
    """Standardised matrices; own=True standardises with the target cohort's own means/SDs (no outcomes)."""
    out = {}
    cl = d["clin"].reindex(ids)[CLIN_EXT]
    m_, s_ = (cl.mean(), cl.std().replace(0, 1)) if own else (prep.c_m, prep.c_s)
    out["clin"] = (((cl - m_) / s_).fillna(0).values, np.ones(len(ids), bool))
    for m in ("ct", "deep"):
        if f"{m}_mu" in d and m in prep.cols:
            mu = d[f"{m}_mu"].reindex(index=ids, columns=prep.cols[m])
            pres = mu.notna().mean(axis=1).values > 0.8
            if own:
                mm, ss = mu.mean(), mu.std().replace(0, 1).fillna(1)
            else:
                mm, ss = prep.__dict__[f"{m}_m"], prep.__dict__[f"{m}_s"]
            out[m] = (((mu - mm) / ss).fillna(0).values, pres)
    return out


def fit_experts(d, ids, seed=0):
    prep = train.Prep(1000, 20, 50).fit(d, list(ids))
    X = design(prep, d, ids)
    c = d["clin"].reindex(ids)
    t, e = c["time_days"].values.astype(float), c["event"].values.astype(int)
    model = {"prep": prep, "experts": {}}
    for m, (Xm, p) in X.items():
        if p.sum() < 15 or e[p].sum() < 5:
            continue
        best, bc = None, -1
        for k in K_GRID.get(m, [None]):
            for l2 in L2_GRID:
                oo = oof_expert(Xm, p, t, e, k, l2, seeds=(seed,))
                ok = ~np.isnan(oo)
                cc = cidx(t[ok], e[ok], oo[ok]) if ok.sum() > 10 else 0.5
                if cc > bc:
                    best, bc = (k, l2), cc
        k, l2 = best
        beta = cox_fit(sub(Xm, k)[p], t[p], e[p], l2)
        r = sub(Xm, k)[p] @ beta
        model["experts"][m] = dict(k=k, l2=l2, beta=beta, mu=r.mean(), sd=r.std() + 1e-9,
                                   feats=(model["prep"].cols[m][: (k or len(beta))] if m != "clin" else CLIN_EXT))
    return model


def predict(model, d, ids, own=False):
    X = design(model["prep"], d, ids, own)
    Z = {}
    for m, ex in model["experts"].items():
        if m not in X:
            continue
        Xm, p = X[m]
        r = sub(Xm, ex["k"]) @ ex["beta"]
        mu, sd = (r[p].mean(), r[p].std() + 1e-9) if (own and p.sum() > 1) else (ex["mu"], ex["sd"])
        Z[m] = np.where(p, (r - mu) / sd, np.nan)
    Z["fused"] = fuse({m: Z[m] for m in model["experts"] if m in Z}, {m: 1.0 for m in model["experts"]})
    return Z


# ------------------------------------------------------------------ statistics
def boot(t, e, Z, keys, B=1000, seed=0, ref="clin"):
    rng = np.random.default_rng(seed)
    n = len(t)
    pt = {k: cidx(*_ok(t, e, Z[k])) for k in keys}
    dr = {k: [] for k in keys}
    for _ in range(B):
        i = rng.integers(0, n, n)
        for k in keys:
            dr[k].append(cidx(*_ok(t[i], e[i], Z[k][i])))
    dr = {k: np.array(v) for k, v in dr.items()}
    res = {k: (pt[k], *np.nanpercentile(dr[k], [2.5, 97.5])) for k in keys}
    diff = dr["fused"] - dr[ref]
    p = 2 * min(np.nanmean(diff <= 0), np.nanmean(diff >= 0))
    res["diff"] = (pt["fused"] - pt[ref], *np.nanpercentile(diff, [2.5, 97.5]), max(p, 1 / B))
    return res


def _ok(t, e, z):
    ok = ~np.isnan(z)
    return t[ok], e[ok], z[ok]


def cox_cont(t, e, x):
    """Univariable Cox for a continuous covariate -> beta, se."""
    ok = ~np.isnan(x); t, e, x = t[ok], e[ok], x[ok]
    o = np.argsort(-t); t, e, x = t[o], e[o], x[o]
    b = 0.0; h = 1.0
    for _ in range(60):
        w = np.exp(b * x); cs = np.cumsum(w); m = np.cumsum(w * x) / cs
        g = np.sum(e * (x - m)); h = np.sum(e * (np.cumsum(w * x * x) / cs - m ** 2))
        if h <= 0:
            break
        st = g / h; b += st
        if abs(st) < 1e-10:
            break
    return b, 1 / np.sqrt(h)


def internal_cv(d, folds=5, repeats=3):
    ids = np.array(d["clin"].index)
    c = d["clin"]
    rows, preds = [], []
    for r in range(repeats):
        for f, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=r).split(ids, c["event"].values)):
            model = fit_experts(d, ids[a], seed=100 * r + f)
            Z = predict(model, d, ids[b])
            ct = c.reindex(ids[b]); t, e = ct["time_days"].values.astype(float), ct["event"].values.astype(int)
            row = {"repeat": r, "fold": f}
            for k in list(model["experts"]) + ["fused"]:
                if k in Z:
                    row[k] = cidx(*_ok(t, e, Z[k]))
            rows.append(row)
            pr = pd.DataFrame({"PatientID": ids[b], "time": t, "event": e, "repeat": r})
            for k in Z:
                pr[k] = Z[k]
            preds.append(pr)
    return pd.DataFrame(rows), pd.concat(preds)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data"))
    ap.add_argument("--fig", default=os.environ.get("UGMRF_FIGS", r"D:\Lung Cancer\paper\figures"))
    a = ap.parse_args()
    out = os.path.join(a.root, "runs", "external_lung1"); os.makedirs(out, exist_ok=True)
    style()
    train.CLIN[:] = CLIN_EXT
    d1 = load_d1(a.root)
    l1, icc_l1 = load_lung1(a.root)
    keep_ids = [i for i in l1["clin"].index if i in l1["ct_mu"].index or i in l1["deep_mu"].index]
    l1["clin"] = l1["clin"].reindex(keep_ids)
    L = []
    say = lambda s: (print(s, flush=True), L.append(s))  # noqa: E731
    c1 = l1["clin"]
    say("=== External validation: NSCLC-Radiogenomics (train, n=%d, %d deaths) -> Lung1 (test, n=%d, %d deaths) ==="
        % (len(d1["clin"]), int(d1["clin"]["event"].sum()), len(c1), int(c1["event"].sum())))
    say(f"Lung1: median follow-up time {np.median(c1['time_days'])/YEAR:.1f} y; stage {c1['stage'].value_counts().to_dict()}")
    for m in ("ct", "deep"):
        shared = [f for f in d1[f"{m}_mu"].columns if f in l1[f"{m}_mu"].columns]
        rob = [f for f in shared if icc_l1[m].get(f, 0) >= 0.75]
        say(f"{m.upper()}: {d1[f'{m}_mu'].shape[1]} NSCLC-Radiogenomics features, {len(shared)} present in Lung1, "
            f"{len(rob)} also robust in Lung1 (ICC >= 0.75)")

    # internal reference (same three-modality model, CV within NSCLC-Radiogenomics)
    say("\n--- Internal 5-fold CV x 3 (NSCLC-Radiogenomics, same three-modality model) ---")
    cvr, cvp = internal_cv(d1)
    for k in ("clin", "ct", "deep", "fused"):
        if k in cvr:
            say(f"{LABEL[k]:16s} C = {cvr[k].mean():.3f} +/- {cvr[k].std():.3f} (15 folds)")
    b_int = np.mean([cox_cont(g["time"].values.astype(float), g["event"].values.astype(int), g["fused"].values)[0]
                     for _, g in cvp.groupby("repeat")])
    int_boot = {}
    for k in ("clin", "ct", "deep", "fused"):
        vals = [cidx(*_ok(g["time"].values.astype(float), g["event"].values.astype(int), g[k].values))
                for _, g in cvp.groupby("repeat")]
        int_boot[k] = np.mean(vals)

    # final model on ALL NSCLC-Radiogenomics patients
    ids1 = np.array(d1["clin"].index)
    variants = {}
    model = fit_experts(d1, ids1, seed=0)
    say("\nFinal model (all NSCLC-Radiogenomics): " + "; ".join(
        f"{LABEL[m]} k={ex['k'] if ex['k'] else len(ex['beta'])}, l2={ex['l2']:g}" for m, ex in model["experts"].items()))
    for m, ex in model["experts"].items():
        say(f"  {LABEL[m]} features: " + ", ".join(map(str, ex["feats"])))
    thr = np.nanmedian(predict(model, d1, ids1)["fused"])
    variants["B"] = (model, True)
    variants["A"] = (model, False)
    # variant C: candidate features robust in both cohorts
    d1c = dict(d1)
    for m in ("ct", "deep"):
        ok = [f for f in d1[f"{m}_mu"].columns if icc_l1[m].get(f, 0) >= 0.75]
        d1c[f"{m}_mu"] = d1[f"{m}_mu"][ok]
    modelC = fit_experts(d1c, ids1, seed=0)
    variants["C"] = (modelC, True)

    ids_l1 = np.array(c1.index)
    t, e = c1["time_days"].values.astype(float), c1["event"].values.astype(int)
    G = censor_surv(t, e)
    names = {"A": "strict transfer", "B": "per-cohort standardisation (primary)", "C": "B + features robust in both cohorts"}
    metrics, Zs = [], {}
    b_ref = cox_cont(cvp["time"].values.astype(float), cvp["event"].values.astype(int), cvp["fused"].values)[0]
    for v in ("B", "A", "C"):
        mdl, own = variants[v]
        Z = predict(mdl, l1, ids_l1, own=own)
        Zs[v] = Z
        keys = [k for k in ("clin", "ct", "deep", "fused") if k in Z]
        res = boot(t, e, Z, keys, B=1000, seed=1)
        say(f"\n--- Lung1, analysis {v}: {names[v]} ---")
        for k in keys:
            pt, lo, hi = res[k]
            say(f"{LABEL[k]:16s} C = {pt:.3f} (95% CI {lo:.3f}-{hi:.3f})")
            metrics.append({"analysis": v, "model": LABEL[k], "C": pt, "lo": lo, "hi": hi})
        dpt, dlo, dhi, p = res["diff"]
        say(f"Fusion - clinical: {dpt:+.3f} (95% CI {dlo:+.3f} to {dhi:+.3f}; bootstrap p = {p:.3f})")
        b, se = cox_cont(t, e, Z["fused"])
        say(f"HR per SD of fused risk {np.exp(b):.2f} (95% CI {np.exp(b-1.96*se):.2f}-{np.exp(b+1.96*se):.2f}), "
            f"p = {2*norm.sf(abs(b/se)):.2g}  (internal NSCLC-Radiogenomics: HR per SD {np.exp(b_ref):.2f})")
        g = Z["fused"] > (0.0 if own else thr)
        if min(g.sum(), (~g).sum()) < 10:
            say(f"High vs low risk: split degenerate with the NSCLC-Radiogenomics cut-off "
                f"(n high/low {g.sum()}/{(~g).sum()}): risk scores shifted between cohorts without harmonisation")
        else:
            hr, lo, hi, _ = cox_binary(t, e, g)
            _, plr = logrank(t, e, g)
            say(f"High vs low risk: HR {hr:.2f} (95% CI {lo:.2f}-{hi:.2f}), log-rank p = {plr:.2g}, "
                f"n high/low {g.sum()}/{(~g).sum()}")
        say("Time-dependent AUC (fusion / clinical): " + "  ".join(
            f"{y} y {td_auc(t, e, Z['fused'], y*YEAR, G):.3f}/{td_auc(t, e, Z['clin'], y*YEAR, G):.3f}" for y in (1, 2, 3)))
        metrics.append({"analysis": v, "model": "Fusion - clinical", "C": dpt, "lo": dlo, "hi": dhi, "p": p})
    pd.DataFrame(metrics).to_csv(os.path.join(out, "metrics.csv"), index=False)
    P = pd.DataFrame({"PatientID": ids_l1, "time": t, "event": e})
    for k, z in Zs["B"].items():
        P[k] = z
    P.to_csv(os.path.join(out, "lung1_predictions.csv"), index=False)
    open(os.path.join(out, "summary.txt"), "w", encoding="utf-8").write("\n".join(L))

    # ------------------------------------------------------------ Figure 6
    fig = plt.figure(figsize=(180 * MM, 66 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1, 1], wspace=0.42, left=0.11, right=0.985, top=0.8, bottom=0.3)
    ax = fig.add_subplot(gs[0, 0])
    met = pd.DataFrame(metrics)
    order = ["fused", "deep", "ct", "clin"]
    for y, k in enumerate(order):
        r = met[(met["analysis"] == "B") & (met["model"] == LABEL[k])]
        if not r.empty:
            r = r.iloc[0]
            ax.plot([r["lo"], r["hi"]], [y - 0.12] * 2, color=COLOR[k], lw=1.2)
            ax.scatter([r["C"]], [y - 0.12], s=18, color=COLOR[k], zorder=3, edgecolor="white", lw=0.5)
        if k in cvr:
            ax.scatter([int_boot[k]], [y + 0.18], s=18, facecolor="white", edgecolor=COLOR[k], lw=1.0, zorder=3)
    ax.axvline(0.5, color=GREY, lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LABEL[k] for k in order])
    ax.set_xlim(0.45, 0.8); ax.set_xlabel("C-index (overall survival)")
    ax.scatter([], [], s=18, color=BLACK, label="Lung1, external (95% CI)")
    ax.scatter([], [], s=18, facecolor="white", edgecolor=BLACK, label="NSCLC-Radiogenomics, internal CV")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=5.8, handletextpad=0.3, ncol=1, frameon=False)
    panel(ax, "a", "Discrimination, internal vs external", below=-0.36)

    axk = fig.add_subplot(gs[0, 1])
    g = Zs["B"]["fused"] > 0.0
    for grp, col, lab in ((False, BLUE, "Low risk"), (True, ORANGE, "High risk")):
        ts, S = km(t[g == grp], e[g == grp])
        axk.step(np.r_[0, ts] / YEAR, np.r_[1, S], where="post", color=col, lw=1.0, label=f"{lab} (n = {int((g == grp).sum())})")
    hr, lo, hi, _ = cox_binary(t, e, g); _, plr = logrank(t, e, g)
    axk.text(0.97, 0.62, f"HR {hr:.2f} (95% CI {lo:.2f}–{hi:.2f})\nLog-rank " +
             ("P < 0.001" if plr < 1e-3 else f"P = {plr:.3f}"), transform=axk.transAxes, ha="right", fontsize=6.3)
    axk.set_xlim(0, 6); axk.set_ylim(0, 1.02); axk.set_xlabel("Time (years)"); axk.set_ylabel("Overall survival probability")
    axk.legend(loc="upper right", fontsize=5.8, handlelength=1.4)
    panel(axk, "b", "Lung1 risk groups (late fusion)", below=-0.36)

    axa = fig.add_subplot(gs[0, 2])
    grid = np.arange(0.5 * YEAR, np.percentile(t, 85), 30.0)
    for k, ls in (("fused", "-"), ("clin", "--"), ("ct", ":"), ("deep", "-.")):
        if k in Zs["B"]:
            axa.plot(grid / YEAR, [td_auc(t, e, Zs["B"][k], x, G) for x in grid], color=COLOR[k], ls=ls,
                     lw=1.1 if k == "fused" else 0.9, label=LABEL[k])
    axa.axhline(0.5, color=GREY, lw=0.5, ls=(0, (2, 2)))
    axa.set_ylim(0.4, 0.9); axa.set_xlabel("Time (years)"); axa.set_ylabel("Time-dependent AUC")
    axa.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=5.8, ncol=2, columnspacing=0.8,
               handlelength=1.8, frameon=False)
    panel(axa, "c", "Lung1 time-dependent AUC", below=-0.36)
    save(fig, a.fig, "Fig6_external_validation")
    say("\nfigure saved: Fig6_external_validation")


if __name__ == "__main__":
    main()
