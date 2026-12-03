"""
Baselines on exactly the same folds and in-fold feature selection as train.py.

  cox_clin          Cox (ridge) on clinical variables                    - all patients
  cox_ct / cox_pet / cox_gene   Cox on the in-fold top-k features      - patients with that modality
  cox_concat        Cox on clinical + all modalities (missing -> 0 after standardising) - all patients
  late_fusion       mean of z-scored risks of the available unimodal Cox models       - all patients

    python baselines.py --cohort "D:\\Lung Cancer\\data\\cohorts\\D1" --out "D:\\Lung Cancer\\data\\runs\\baselines"
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold, train_test_split

from eval_metrics import c_index
from train import CLIN, Prep, load


def cox_fit(X, time, event, l2=1.0):
    """Ridge-penalised Cox (Breslow ties), fitted with L-BFGS."""
    order = np.argsort(-time)
    X, time, event = X[order], time[order], event[order]

    def f(beta):
        eta = X @ beta
        m = eta.max()
        w = np.exp(eta - m)
        cs = np.cumsum(w)                      # risk set sums (sorted by decreasing time)
        log_rs = np.log(cs) + m
        ll = np.sum(event * (eta - log_rs))
        wx = np.cumsum(w[:, None] * X, axis=0) / cs[:, None]
        grad = (event[:, None] * (X - wx)).sum(0)
        return -ll + 0.5 * l2 * beta @ beta, -grad + l2 * beta

    res = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    return res.x


def matrices(prep, d, ids):
    """Standardised design matrices per modality (+ presence) using the fitted Prep."""
    out = {}
    cl = d["clin"].reindex(ids)[CLIN]
    out["clin"] = (((cl - prep.c_m) / prep.c_s).fillna(0).values, np.ones(len(ids), bool))
    for m in ("ct", "pet"):
        if f"{m}_mu" in d:
            mu = d[f"{m}_mu"].reindex(index=ids, columns=prep.cols[m])
            pres = mu.notna().mean(axis=1).values > 0.8
            z = ((mu - prep.__dict__[f"{m}_m"]) / prep.__dict__[f"{m}_s"]).fillna(0).values
            out[m] = (z, pres)
    if "gene" in d:
        g = d["gene"].reindex(ids).reindex(columns=prep.genes)
        pres = g.notna().mean(axis=1).values > 0.5
        out["gene"] = (((g - prep.g_m) / prep.g_s).fillna(0).values, pres)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--k-rad", type=int, default=20)
    ap.add_argument("--k-gene", type=int, default=50)
    ap.add_argument("--l2", type=float, default=5.0)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--endpoint", choices=["os", "rfs"], default="os")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load(a.cohort)
    if a.endpoint == "rfs":
        d["clin"]["time_days"], d["clin"]["event"] = d["clin"]["rfs_time"], d["clin"]["rfs_event"]
        d["clin"] = d["clin"][d["clin"]["time_days"] > 0]
    ids = np.array(d["clin"].index)
    ev = d["clin"]["event"].values
    rows = []
    for r in range(a.repeats):
        skf = StratifiedKFold(a.folds, shuffle=True, random_state=r)
        for f, (tr_i, te_i) in enumerate(skf.split(ids, ev)):
            seed = 100 * r + f
            tr = list(ids[tr_i])
            tr_in = tr  # Cox baselines need no early-stopping split: use the whole training fold
            te = list(ids[te_i])
            prep = Prep(1000, a.k_rad, a.k_gene).fit(d, tr_in)
            Mtr, Mte = matrices(prep, d, tr_in), matrices(prep, d, te)
            ctr = d["clin"].reindex(tr_in)
            cte = d["clin"].reindex(te)
            t_tr, e_tr = ctr["time_days"].values, ctr["event"].values.astype(int)
            t_te, e_te = cte["time_days"].values, cte["event"].values.astype(int)
            row = {"repeat": r, "fold": f}
            z_te = {}
            for m, (Xtr, ptr) in Mtr.items():
                Xte, pte = Mte[m]
                if ptr.sum() < 10 or e_tr[ptr].sum() < 3:
                    continue
                beta = cox_fit(Xtr[ptr], t_tr[ptr], e_tr[ptr], a.l2)
                rtr, rte = Xtr[ptr] @ beta, Xte @ beta
                z_te[m] = np.where(pte, (rte - rtr.mean()) / (rtr.std() + 1e-9), np.nan)
                if pte.sum() >= 5 and e_te[pte].sum() >= 2:
                    row[f"cox_{m}"] = c_index(t_te[pte], e_te[pte], rte[pte])
            # concatenation (missing modality -> zeros = training mean)
            Xtr_c = np.hstack([Mtr[m][0] for m in Mtr])
            Xte_c = np.hstack([Mte[m][0] for m in Mte])
            beta = cox_fit(Xtr_c, t_tr, e_tr, a.l2)
            row["cox_concat"] = c_index(t_te, e_te, Xte_c @ beta)
            # late fusion: average the available unimodal z-scored risks
            Z = np.vstack([z_te[m] for m in z_te])
            row["late_fusion"] = c_index(t_te, e_te, np.nanmean(Z, axis=0))
            rows.append(row)
            print(f"r{r} f{f} " + "  ".join(f"{k}={v:.3f}" for k, v in row.items() if k not in ("repeat", "fold")),
                  flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "baseline_metrics.csv"), index=False)
    summ = df.drop(columns=["repeat", "fold"]).agg(["mean", "std"]).T
    summ.to_csv(os.path.join(a.out, "baseline_summary.csv"))
    # side-by-side with UG-MRF runs if present
    runs = os.path.dirname(a.out)
    for name in ("ugmrf_full", "ugmrf_v2", f"ugmrf_v3_{a.endpoint}"):
        p = os.path.join(runs, name, "cv_summary.csv")
        if os.path.exists(p):
            s = pd.read_csv(p, index_col=0)
            summ.loc[f"UG-MRF ({name})"] = s.loc["c_index", ["mean", "sd"]].values
    print("\nC-index (mean, sd over 15 folds):")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
