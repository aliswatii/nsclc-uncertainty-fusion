"""
Fusion v2: can a learned fusion beat late fusion when everyone gets the SAME tuned experts?

Per outer fold (same 5x3 folds as before), inside the training fold only:
  1. Expert tuning per modality: grid over k (number of in-fold selected features) and ridge l2,
     scored by out-of-fold C-index (5-fold inner CV). Expert = linear Cox with the best setting.
  2. Out-of-fold expert risks (3 x repeated 5-fold, tuned settings) -> reliability rho_m = |C_oof - 0.5|
     and the training data for the learned fusions.
Methods (all use the same tuned experts):
  late_fusion_tuned   mean of z-scored expert risks over available modalities
  rel_weighted        weights rho_m
  rel_gamma (ours)    weights rho_m ** gamma, gamma in {0,0.5,1,2,4} chosen by OOF C-index (gamma=0 = late fusion)
  simplex_stack       non-negative weights summing to 1, fitted by Cox partial likelihood on OOF risks,
                      shrunk toward equal weights (lambda chosen by 3-fold CV on the OOF rows)
  late_fusion_orig    late fusion with the fixed experts used in the first benchmark (reference)

    python fusion_v2.py --cohort "D:\\Lung Cancer\\data\\cohorts\\D1" --out "...\\runs\\fusion2_os" --endpoint os
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold

from baselines import cox_fit, matrices
from eval_metrics import c_index
import train
from train import Prep, load

CLIN_SETS = {
    "basic": ["age", "male", "t_stage", "n_stage", "adeno", "smoker"],
    "pathology": ["age", "male", "t_stage", "n_stage", "adeno", "smoker",
                  "grade", "lvi", "pleural", "gg_pct", "m_stage", "path_missing"],
}
CLIN_SETS["pathology_adjuvant"] = CLIN_SETS["pathology"] + ["adjuvant"]

K_GRID = {"clin": [None], "ct": [5, 10, 20], "pet": [5, 10, 20], "deep": [5, 10, 20], "gene": [10, 25, 50]}
L2_GRID = [1.0, 5.0, 20.0, 80.0]
GAMMAS = [0.0, 0.5, 1.0, 2.0, 4.0]


def zs(train_r, r):
    return (r - train_r.mean()) / (train_r.std() + 1e-9)


def sub(X, k):
    return X if k is None else X[:, :k]  # Prep keeps columns ordered by in-fold univariate score


def oof_expert(X, p, t, e, k, l2, seeds=(0,), folds=5):
    """Out-of-fold z-scored risks for one expert setting (NaN where modality missing)."""
    n = len(t)
    acc = np.zeros(n); cnt = np.zeros(n)
    for sd in seeds:
        for a, b in StratifiedKFold(folds, shuffle=True, random_state=sd).split(np.zeros(n), e):
            pa = np.zeros(n, bool); pa[a] = True; pa &= p
            pb = np.zeros(n, bool); pb[b] = True; pb &= p
            if pa.sum() < 10 or e[pa].sum() < 3 or not pb.any():
                continue
            beta = cox_fit(sub(X, k)[pa], t[pa], e[pa], l2)
            acc[pb] += zs(sub(X, k)[pa] @ beta, sub(X, k)[pb] @ beta); cnt[pb] += 1
    out = np.full(n, np.nan)
    out[cnt > 0] = acc[cnt > 0] / cnt[cnt > 0]
    return out


def fuse(Z, w):
    """Z: dict m -> (n,) z-scores with NaN for missing; w: dict m -> weight (scalar)."""
    num = 0.0; den = 0.0
    for m, z in Z.items():
        ok = ~np.isnan(z)
        num = num + np.where(ok, w[m] * np.nan_to_num(z), 0.0)
        den = den + np.where(ok, w[m], 0.0)
    return num / np.maximum(den, 1e-12)


def cox_pll(r, t, e):
    o = np.argsort(-t)
    r, e = r[o], e[o]
    m = r.max()
    return float(np.sum(e * (r - (np.log(np.cumsum(np.exp(r - m))) + m))))


def simplex_fit(Z, t, e, lam):
    mods = list(Z)
    M = len(mods)

    def obj(theta):
        w = np.exp(theta - theta.max()); w /= w.sum()
        r = fuse(Z, dict(zip(mods, w)))
        return -cox_pll(r, t, e) / max(e.sum(), 1) + lam * np.sum((w - 1.0 / M) ** 2)
    res = minimize(obj, np.zeros(M), method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4})
    w = np.exp(res.x - res.x.max()); w /= w.sum()
    return dict(zip(mods, w))


def run_fold(d, tr, te, a, seed):
    prep = Prep(1000, 20, 50).fit(d, tr)  # keep the top 20 / 50 ranked; k-grid picks a prefix of these
    Mtr, Mte = matrices(prep, d, tr), matrices(prep, d, te)
    if "deep_mu" in d:
        for M, ids in ((Mtr, tr), (Mte, te)):
            mu = d["deep_mu"].reindex(index=ids, columns=prep.cols["deep"])
            M["deep"] = (((mu - prep.deep_m) / prep.deep_s).fillna(0).values, mu.notna().mean(axis=1).values > 0.8)
    ctr, cte = d["clin"].reindex(tr), d["clin"].reindex(te)
    t, e = ctr["time_days"].values, ctr["event"].values.astype(int)
    tt, et = cte["time_days"].values, cte["event"].values.astype(int)
    row, info = {}, {}

    Z_te, Z_oof, Z_te_orig = {}, {}, {}
    for m, (X, p) in Mtr.items():
        if p.sum() < 15 or e[p].sum() < 5:
            continue
        # 1) tune (k, l2) by inner OOF C-index
        best, best_c = None, -1
        for k in K_GRID.get(m, [None]):
            for l2 in L2_GRID:
                oo = oof_expert(X, p, t, e, k, l2, seeds=(seed,))
                ok = ~np.isnan(oo)
                c = c_index(t[ok], e[ok], oo[ok]) if ok.sum() > 10 else 0.5
                if c > best_c:
                    best, best_c = (k, l2), c
        k, l2 = best
        info[m] = {"k": k, "l2": l2}
        beta = cox_fit(sub(X, k)[p], t[p], e[p], l2)
        Xte, pte = Mte[m]
        Z_te[m] = np.where(pte, zs(sub(X, k)[p] @ beta, sub(Xte, k) @ beta), np.nan)
        # 2) repeated OOF risks with the tuned setting (training fold only)
        Z_oof[m] = oof_expert(X, p, t, e, k, l2, seeds=(seed, seed + 1, seed + 2))
        # reference: fixed expert of the first benchmark (k=20 / 50 genes, l2=5)
        b0 = cox_fit(X[p], t[p], e[p], 5.0)
        Z_te_orig[m] = np.where(pte, zs(X[p] @ b0, Xte @ b0), np.nan)
        if pte.sum() >= 5 and et[pte].sum() >= 2:
            row[f"expert_{m}"] = c_index(tt[pte], et[pte], Z_te[m][pte])

    rho = {}
    for m, z in Z_oof.items():
        ok = ~np.isnan(z)
        rho[m] = max(abs(c_index(t[ok], e[ok], z[ok]) - 0.5), 1e-3) if ok.sum() > 10 else 1e-3
    info["rho"] = rho

    ones = {m: 1.0 for m in Z_te}
    row["late_fusion_orig"] = c_index(tt, et, fuse(Z_te_orig, ones))
    row["late_fusion_tuned"] = c_index(tt, et, fuse(Z_te, ones))
    row["rel_weighted"] = c_index(tt, et, fuse(Z_te, rho))

    # gamma chosen on OOF fused C-index (training fold only)
    oof_c = {}
    for g in GAMMAS:
        r = fuse(Z_oof, {m: rho[m] ** g for m in rho})
        ok = ~np.isnan(r)
        oof_c[g] = c_index(t[ok], e[ok], r[ok])
    g_best = max(oof_c, key=lambda g: (round(oof_c[g], 4), -g))
    info["gamma"] = g_best
    row["rel_gamma (ours)"] = c_index(tt, et, fuse(Z_te, {m: rho[m] ** g_best for m in rho}))

    # simplex stacking with lambda by 3-fold CV over the OOF rows
    lam_c = {}
    for lam in (0.1, 1.0, 10.0):
        cs = []
        for a_, b_ in StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(t)), e):
            w = simplex_fit({m: z[a_] for m, z in Z_oof.items()}, t[a_], e[a_], lam)
            r = fuse({m: z[b_] for m, z in Z_oof.items()}, w)
            cs.append(c_index(t[b_], e[b_], r))
        lam_c[lam] = np.mean(cs)
    lam = max(lam_c, key=lam_c.get)
    w = simplex_fit(Z_oof, t, e, lam)
    info["simplex_w"] = {m: round(v, 3) for m, v in w.items()}
    row["simplex_stack"] = c_index(tt, et, fuse(Z_te, w))

    # per-patient test predictions (for Kaplan-Meier, time-dependent AUC and bootstrap CIs).
    # threshold = median of the training-fold OOF fused risk, so the high/low split uses training data only
    r_oof = fuse(Z_oof, ones)
    preds = pd.DataFrame({"PatientID": te, "time": tt, "event": et,
                          "late_fusion_tuned": fuse(Z_te, ones),
                          "thr_late_fusion_tuned": np.nanmedian(r_oof)})
    for m in Z_te:
        preds[f"expert_{m}"] = Z_te[m]
        preds[f"thr_expert_{m}"] = np.nanmedian(Z_oof[m])
    return row, info, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", choices=["os", "rfs"], default="os")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--clin-set", choices=list(CLIN_SETS), default="basic",
                    help="clinical variables for the clinical expert")
    a = ap.parse_args()
    train.CLIN[:] = CLIN_SETS[a.clin_set]  # in place: Prep and baselines.matrices share this list
    if a.smoke:
        a.folds, a.repeats = 2, 1
    os.makedirs(a.out, exist_ok=True)
    d = load(a.cohort)
    if a.endpoint == "rfs":
        d["clin"]["time_days"], d["clin"]["event"] = d["clin"]["rfs_time"], d["clin"]["rfs_event"]
        d["clin"] = d["clin"][d["clin"]["time_days"] > 0]
    ids = np.array(d["clin"].index)
    ev = d["clin"]["event"].values
    print(f"endpoint={a.endpoint}: {len(ids)} patients, {int(ev.sum())} events; clinical set "
          f"'{a.clin_set}': {train.CLIN}", flush=True)
    miss = d["clin"][train.CLIN].isna().mean().round(2)
    print("missing fraction per clinical variable:", miss[miss > 0].to_dict(), flush=True)
    rows, infos, preds = [], [], []
    for r in range(a.repeats):
        for f, (i, j) in enumerate(StratifiedKFold(a.folds, shuffle=True, random_state=r).split(ids, ev)):
            row, info, pr = run_fold(d, list(ids[i]), list(ids[j]), a, seed=100 * r + f)
            row.update(repeat=r, fold=f); rows.append(row)
            pr["repeat"], pr["fold"] = r, f; preds.append(pr)
            infos.append({"repeat": r, "fold": f, "gamma": info["gamma"],
                          **{f"rho_{m}": v for m, v in info["rho"].items()},
                          **{f"w_{m}": v for m, v in info["simplex_w"].items()},
                          **{f"k_{m}": info[m]["k"] for m in info if isinstance(info[m], dict) and "k" in info[m]},
                          **{f"l2_{m}": info[m]["l2"] for m in info if isinstance(info[m], dict) and "l2" in info[m]}})
            print(f"r{r} f{f}  late_orig={row['late_fusion_orig']:.3f}  late_tuned={row['late_fusion_tuned']:.3f}  "
                  f"rel_gamma={row['rel_gamma (ours)']:.3f} (gamma={info['gamma']})  "
                  f"simplex={row['simplex_stack']:.3f}", flush=True)
    df, inf = pd.DataFrame(rows), pd.DataFrame(infos)
    df.to_csv(os.path.join(a.out, "fusion2_metrics.csv"), index=False)
    inf.to_csv(os.path.join(a.out, "fusion2_choices.csv"), index=False)
    pd.concat(preds).to_csv(os.path.join(a.out, "predictions.csv"), index=False)
    ref = "late_fusion_tuned"
    lines = []
    for c in ["rel_gamma (ours)", "rel_weighted", "simplex_stack", "late_fusion_tuned", "late_fusion_orig"] + \
             sorted(c for c in df if c.startswith("expert_")):
        s = f"{c:20s} {df[c].mean():.3f} ± {df[c].std():.3f}"
        if c != ref:
            mm = df[[c, ref]].dropna()
            if (mm[c] - mm[ref]).abs().sum() > 0:
                s += f"   vs late_fusion_tuned {mm[c].mean() - mm[ref].mean():+.3f} (p={wilcoxon(mm[c], mm[ref]).pvalue:.3f})"
        lines.append(s)
    lines.append(f"gamma chosen per fold: {inf.gamma.value_counts().sort_index().to_dict()}")
    lines.append("mean reliability rho: " + str(inf.filter(like='rho_').mean().round(3).to_dict()))
    lines.append("mean simplex weights: " + str(inf.filter(like='w_').mean().round(3).to_dict()))
    lines.append("tuned k (most common): " + str({c[2:]: inf[c].dropna().mode().iat[0]
                                                   for c in inf if c.startswith('k_') and inf[c].notna().any()}))
    lines.append("tuned l2 (most common): " + str({c[3:]: inf[c].dropna().mode().iat[0]
                                                    for c in inf if c.startswith('l2_') and inf[c].notna().any()}))
    txt = (f"\n=== Fusion v2, endpoint {a.endpoint.upper()}, clinical set '{a.clin_set}' "
           f"(C-index over {len(df)} folds; all methods share tuned experts) ===\n" + "\n".join(lines))
    open(os.path.join(a.out, "summary.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
