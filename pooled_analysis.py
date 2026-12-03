"""
Pooled analysis: NSCLC-Radiogenomics + Lung1 (n ~ 632, ~ 436 deaths), overall survival.

Shared modalities: clinical (age, sex, T, N, histology), CT radiomics (the 179 robust NSCLC-Radiogenomics features),
FMCIB deep CT features. Every feature is standardised WITHIN its cohort (label-free harmonisation), all Cox models
are STRATIFIED by cohort (separate baseline hazards) and discrimination is the cohort-stratified C-index (only
pairs from the same cohort are compared), so cohort membership itself cannot create apparent discrimination.

5-fold CV x 3 (folds stratified by cohort x event). In each training fold: experts tuned exactly as before
(in-fold ranking, inner 5-fold CV over k and ridge penalty), then three fusion rules:
  equal       equal-weight late fusion (the paper's main model)
  reliability weights |C_oof - 0.5| from out-of-fold expert risks
  stacking    stratified Cox model fitted on the out-of-fold expert risks (free, learned weights)
With ~350 training events per fold (vs ~50 in NSCLC-Radiogenomics alone), Proposition 3 predicts that learned
weights should no longer lose to equal weights.

Outputs: <root>/runs/pooled/{summary.txt, folds.csv, predictions.csv, stack_weights.csv}
         <fig>/Fig7_pooled_analysis.{pdf,tiff,png}

    python pooled_analysis.py [--root "D:\\Lung Cancer\\data"] [--fig "D:\\Lung Cancer\\paper\\figures"]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import train  # noqa: E402
from external_validation import CLIN_EXT, load_d1, load_lung1  # noqa: E402
from make_figures import BLACK, BLUE, GREY, MM, ORANGE, panel, save, style  # noqa: E402

AQUA = "#00b894"
K_GRID = {"clin": [None], "ct": [5, 10, 20], "deep": [5, 10, 20]}
L2_GRID = [1.0, 5.0, 20.0, 80.0]
LABEL = {"clin": "Clinical", "ct": "CT radiomics", "deep": "FMCIB deep CT", "equal": "Late fusion (equal)",
         "reliability": "Reliability-weighted", "stacking": "Cox stacking (learned)"}
COHORT = {0: "NSCLC-Radiogenomics", 1: "Lung1"}


# ------------------------------------------------------------------ data
def zcohort(df, g):
    out = df.copy()
    for c in np.unique(g):
        m = g == c
        sub = df[m]
        out[m] = (sub - sub.mean()) / sub.std().replace(0, 1).fillna(1)
    return out


def build(root):
    d1 = load_d1(root)
    l1, _ = load_lung1(root)
    c1 = l1["clin"]
    clin = pd.concat([d1["clin"][["time_days", "event"] + CLIN_EXT].assign(cohort=0),
                      c1[["time_days", "event"] + CLIN_EXT].assign(cohort=1)])
    clin = clin[clin["time_days"] > 0]
    g = clin["cohort"].values
    clin[CLIN_EXT] = zcohort(clin[CLIN_EXT], g).fillna(0)
    feats = {}
    for m in ("ct", "deep"):
        cols = [c for c in d1[f"{m}_mu"].columns if c in l1[f"{m}_mu"].columns]
        mu = pd.concat([d1[f"{m}_mu"][cols], l1[f"{m}_mu"][cols]])
        mu = mu[~mu.index.duplicated()].reindex(clin.index)
        feats[m] = zcohort(mu, g)  # rows of patients without the modality stay NaN
    return clin, feats


# ------------------------------------------------------------------ stratified Cox and C-index
def cox_strat(X, t, e, g, l2):
    parts = []
    for s in np.unique(g):
        m = g == s
        o = np.argsort(-t[m])
        ts = t[m][o]
        last = np.searchsorted(-ts, -ts, side="right") - 1  # Breslow ties: risk set = all with time >= t_i
        parts.append((X[m][o], e[m][o].astype(float), last))

    def f(beta):
        val, grad = 0.0, np.zeros_like(beta)
        for Xs, es, last in parts:
            eta = Xs @ beta; mx = eta.max(); w = np.exp(eta - mx)
            cs = np.cumsum(w)[last]
            wx = np.cumsum(w[:, None] * Xs, axis=0)[last] / cs[:, None]
            val -= np.sum(es * (eta - np.log(cs) - mx))
            grad -= (es[:, None] * (Xs - wx)).sum(0)
        return val + 0.5 * l2 * beta @ beta, grad + l2 * beta
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def c_strat(t, e, r, g):
    num = den = 0.0
    for s in np.unique(g):
        m = (g == s) & ~np.isnan(r)
        tt, ee, rr = t[m], e[m], r[m]
        ev = ee == 1
        if ev.sum() == 0:
            continue
        comp = tt[None, :] > tt[ev][:, None]
        d = rr[ev][:, None] - rr[None, :]
        num += ((d > 0) & comp).sum() + 0.5 * ((d == 0) & comp).sum()
        den += comp.sum()
    return num / den if den else np.nan


def rank_features(X, t, e, g):
    score = np.zeros(X.shape[1]); wsum = 0.0
    for s in np.unique(g):
        m = g == s
        if e[m].sum() < 3:
            continue
        score += e[m].sum() * train.univariate_c(X[m], t[m], e[m].astype(int)); wsum += e[m].sum()
    return np.argsort(score / max(wsum, 1))[::-1]


# ------------------------------------------------------------------ experts and fusion
def oof(X, t, e, g, k, l2, seed, folds=5):
    n = len(t); out = np.full(n, np.nan)
    lab = g * 2 + e
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(n), lab):
        Xa = X[a][:, :k] if k else X[a]
        beta = cox_strat(Xa, t[a], e[a], g[a], l2)
        ra = Xa @ beta
        rb = (X[b][:, :k] if k else X[b]) @ beta
        out[b] = (rb - ra.mean()) / (ra.std() + 1e-9)
    return out


def fit_expert(X, t, e, g, m, seed):
    best, bc = None, -1
    for k in K_GRID[m]:
        for l2 in L2_GRID:
            c = c_strat(t, e, oof(X, t, e, g, k, l2, seed), g)
            if c > bc:
                best, bc = (k, l2), c
    k, l2 = best
    Xk = X[:, :k] if k else X
    beta = cox_strat(Xk, t, e, g, l2)
    r = Xk @ beta
    return dict(k=k, l2=l2, beta=beta, mu=r.mean(), sd=r.std() + 1e-9, oof=oof(X, t, e, g, k, l2, seed + 7))


def fuse(Z, w):
    num = den = 0.0
    for m, z in Z.items():
        ok = ~np.isnan(z)
        num = num + np.where(ok, w[m] * np.nan_to_num(z), 0.0)
        den = den + np.where(ok, abs(w[m]), 0.0)
    return num / np.maximum(den, 1e-12)


def run_fold(clin, feats, tr, te, seed):
    t, e, g = (clin[c].values[tr] for c in ("time_days", "event", "cohort"))
    t = t.astype(float); e = e.astype(int); g = g.astype(int)
    tt, et, gt = (clin[c].values[te] for c in ("time_days", "event", "cohort"))
    Z_te, Z_oof, info = {}, {}, {}
    mats = {"clin": clin[CLIN_EXT].values}
    mats.update({m: f.values for m, f in feats.items()})
    for m, M in mats.items():
        p = ~np.isnan(M[tr]).any(axis=1) if m != "clin" else np.ones(len(tr), bool)
        Xtr = np.nan_to_num(M[tr][p])
        if m != "clin":
            order = rank_features(Xtr, t[p], e[p], g[p])[:20]
            Xtr = Xtr[:, order]
        ex = fit_expert(Xtr, t[p], e[p], g[p], m, seed)
        info[m] = (ex["k"], ex["l2"])
        Xte = M[te][:, order] if m != "clin" else M[te]
        pte = ~np.isnan(Xte).any(axis=1)
        Xte = np.nan_to_num(Xte)
        Xte = Xte[:, :ex["k"]] if ex["k"] else Xte
        Z_te[m] = np.where(pte, (Xte @ ex["beta"] - ex["mu"]) / ex["sd"], np.nan)
        zo = np.full(len(tr), np.nan); zo[p] = ex["oof"]; Z_oof[m] = zo
    eq = {m: 1.0 for m in Z_te}
    rel = {m: abs(c_strat(t, e, Z_oof[m], g) - 0.5) for m in Z_te}
    S = np.column_stack([np.nan_to_num(Z_oof[m]) for m in Z_te])
    wst = cox_strat(S, t, e, g, 0.01)
    stack = dict(zip(Z_te, wst))
    R = {m: Z_te[m] for m in Z_te}
    R["equal"] = fuse(Z_te, eq)
    R["reliability"] = fuse(Z_te, rel)
    R["stacking"] = np.column_stack([np.nan_to_num(Z_te[m]) for m in Z_te]) @ wst
    return R, (tt.astype(float), et.astype(int), gt.astype(int)), info, stack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data"))
    ap.add_argument("--fig", default=os.environ.get("UGMRF_FIGS", r"D:\Lung Cancer\paper\figures"))
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    out = os.path.join(a.root, "runs", "pooled"); os.makedirs(out, exist_ok=True); os.makedirs(a.fig, exist_ok=True)
    style()
    clin, feats = build(a.root)
    L = []
    say = lambda s: (print(s, flush=True), L.append(s))  # noqa: E731
    for c in (0, 1):
        m = clin["cohort"] == c
        say(f"{COHORT[c]}: {m.sum()} patients, {int(clin.loc[m, 'event'].sum())} deaths")
    say(f"Features: CT {feats['ct'].shape[1]}, FMCIB {feats['deep'].shape[1]} (standardised within cohort)")
    lab = clin["cohort"].values * 2 + clin["event"].values
    rows, preds, weights = [], [], []
    keys = ["clin", "ct", "deep", "equal", "reliability", "stacking"]
    for r in range(a.repeats):
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=r).split(np.zeros(len(clin)), lab)):
            R, (tt, et, gt), info, stack = run_fold(clin, feats, tr, te, seed=100 * r + f)
            row = {"repeat": r, "fold": f}
            for k in keys:
                row[k] = c_strat(tt, et, R[k], gt)
                for c in (0, 1):
                    m = gt == c
                    row[f"{k}_c{c}"] = c_strat(tt[m], et[m], R[k][m], gt[m])
            rows.append(row)
            weights.append({"repeat": r, "fold": f, **{f"w_{m}": w for m, w in stack.items()}})
            pr = pd.DataFrame({"PatientID": clin.index[te], "time": tt, "event": et, "cohort": gt, "repeat": r})
            for k in keys:
                pr[k] = R[k]
            preds.append(pr)
            print(f"  repeat {r} fold {f}: " + "  ".join(f"{k} {row[k]:.3f}" for k in keys) +
                  "  | " + ", ".join(f"{m} k={v[0]} l2={v[1]:g}" for m, v in info.items()), flush=True)
    F = pd.DataFrame(rows); P = pd.concat(preds); W = pd.DataFrame(weights)
    F.to_csv(os.path.join(out, "folds.csv"), index=False); P.to_csv(os.path.join(out, "predictions.csv"), index=False)
    W.to_csv(os.path.join(out, "stack_weights.csv"), index=False)

    say("\n--- Cohort-stratified C-index, mean +/- s.d. over 15 folds (paired Wilcoxon vs equal late fusion) ---")
    for k in keys:
        s = f"{LABEL[k]:24s} {F[k].mean():.3f} +/- {F[k].std():.3f}   NSCLC-Radiogenomics {F[k+'_c0'].mean():.3f}   Lung1 {F[k+'_c1'].mean():.3f}"
        if k != "equal":
            s += f"   p = {wilcoxon(F[k], F['equal']).pvalue:.3f}"
        say(s)
    # paired bootstrap on pooled out-of-fold predictions (cohort-stratified resampling)
    rng = np.random.default_rng(0)
    reps = [g for _, g in P.groupby("repeat")]
    pt = {k: np.mean([c_strat(x["time"].values, x["event"].values, x[k].values, x["cohort"].values) for x in reps])
          for k in keys}
    D = {k: [] for k in keys}
    for _ in range(500):
        vals = {k: [] for k in keys}
        for x in reps:
            idx = np.concatenate([rng.choice(np.where(x["cohort"].values == c)[0], (x["cohort"].values == c).sum())
                                  for c in (0, 1)])
            xx = x.iloc[idx]
            for k in keys:
                vals[k].append(c_strat(xx["time"].values, xx["event"].values, xx[k].values, xx["cohort"].values))
        for k in keys:
            D[k].append(np.mean(vals[k]))
    D = {k: np.array(v) for k, v in D.items()}
    say("\n--- Pooled out-of-fold C (mean of 3 repeats), 95% bootstrap CI ---")
    for k in keys:
        lo, hi = np.percentile(D[k], [2.5, 97.5])
        say(f"{LABEL[k]:24s} {pt[k]:.3f} ({lo:.3f}-{hi:.3f})")
    for k, ref in (("equal", "clin"), ("stacking", "equal"), ("reliability", "equal")):
        dd = D[k] - D[ref]; lo, hi = np.percentile(dd, [2.5, 97.5])
        p = max(2 * min((dd <= 0).mean(), (dd >= 0).mean()), 1 / len(dd))
        say(f"{LABEL[k]} - {LABEL[ref]}: {pt[k]-pt[ref]:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}; p = {p:.3f})")
    say("\nLearned stacking weights (mean +/- s.d. over folds): " +
        ", ".join(f"{LABEL[c[2:]]} {W[c].mean():.2f} +/- {W[c].std():.2f}" for c in W.columns if c.startswith("w_")))
    open(os.path.join(out, "summary.txt"), "w", encoding="utf-8").write("\n".join(L))

    # ------------------------------------------------------------ Figure 7
    fig = plt.figure(figsize=(180 * MM, 70 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.55, left=0.17, right=0.98, top=0.8, bottom=0.27)
    ax = fig.add_subplot(gs[0, 0])
    order = keys[::-1]
    col = {"clin": GREY, "ct": BLUE, "deep": AQUA, "equal": BLACK, "reliability": "#7a7a7a", "stacking": ORANGE}
    for y, k in enumerate(order):
        lo, hi = np.percentile(D[k], [2.5, 97.5])
        ax.plot([lo, hi], [y, y], color=col[k], lw=1.2)
        ax.scatter([pt[k]], [y], s=20, color=col[k], zorder=3, edgecolor="white", lw=0.5)
        ax.scatter([F[k + "_c0"].mean()], [y + 0.28], marker="^", s=13, facecolor="white", edgecolor=col[k], lw=0.8)
        ax.scatter([F[k + "_c1"].mean()], [y - 0.28], marker="v", s=13, facecolor="white", edgecolor=col[k], lw=0.8)
    ax.axvline(0.5, color=GREY, lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LABEL[k] for k in order])
    ax.set_xlabel("Cohort-stratified C-index (overall survival)")
    ax.scatter([], [], s=20, color=BLACK, label="Pooled (95% CI)")
    ax.scatter([], [], marker="^", s=13, facecolor="white", edgecolor=BLACK, label="NSCLC-Radiogenomics patients")
    ax.scatter([], [], marker="v", s=13, facecolor="white", edgecolor=BLACK, label="Lung1 patients")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, fontsize=5.8, frameon=False, handletextpad=0.2,
              columnspacing=0.9)
    panel(ax, "a", "Discrimination of experts and fusion rules", below=-0.33)
    axw = fig.add_subplot(gs[0, 1])
    wc = [c for c in W.columns if c.startswith("w_")]
    data = [W[c].values for c in wc]
    bp = axw.boxplot(data, vert=False, widths=0.5, patch_artist=True, medianprops=dict(color=BLACK, lw=0.9),
                     whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7), flierprops=dict(markersize=2))
    for b, c in zip(bp["boxes"], wc):
        b.set_facecolor(col[c[2:]]); b.set_alpha(0.55); b.set_linewidth(0.6)
    axw.set_yticks(range(1, len(wc) + 1)); axw.set_yticklabels([LABEL[c[2:]] for c in wc])
    axw.axvline(0, color=GREY, lw=0.5)
    axw.set_xlabel("Learned stacking weight (15 folds)")
    panel(axw, "b", "Stability of learned weights", below=-0.33)
    save(fig, a.fig, "Fig7_pooled_analysis")
    say("figure saved: Fig7_pooled_analysis")


if __name__ == "__main__":
    main()
