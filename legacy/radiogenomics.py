"""
Uncertainty-weighted radiogenomic association analysis.

Links robust radiomic features and the model's risk score to transcriptomic pathway
activity, weighting each patient by model confidence (1 - u), and reports FDR-controlled
associations. Pathway score = mean z-scored expression of genes in each set (a simple,
transparent stand-in for ssGSEA/GSVA; swap in gseapy.ssgsea if preferred).

    python radiogenomics.py --cohort cohorts/D1 --pred runs/d1_cv/cv_predictions.csv \
        --gmt h.all.v2024.1.Hs.symbols.gmt --out runs/d1_cv/radiogenomics
Hallmark GMT: https://www.gsea-msigdb.org/gsea/msigdb  (free registration)
"""
import argparse
import os

import numpy as np
import pandas as pd


def read_gmt(p):
    sets = {}
    for line in open(p):
        x = line.rstrip("\n").split("\t")
        sets[x[0]] = set(x[2:])
    return sets


def pathway_scores(gene, sets, min_size=10):
    z = (gene - gene.mean()) / gene.std().replace(0, 1)
    cols = {c.upper(): c for c in z.columns}
    out = {}
    for name, gs in sets.items():
        hit = [cols[g] for g in gs if g in cols]
        if len(hit) >= min_size:
            out[name] = z[hit].mean(1)
    return pd.DataFrame(out)


def wspearman(x, y, w):
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    w = w / w.sum()
    mx, my = (w * rx).sum(), (w * ry).sum()
    cov = (w * (rx - mx) * (ry - my)).sum()
    return cov / np.sqrt((w * (rx - mx) ** 2).sum() * (w * (ry - my) ** 2).sum())


def perm_p(x, y, w, n=2000, rng=np.random.default_rng(0)):
    r0 = wspearman(x, y, w)
    null = np.array([wspearman(x, rng.permutation(y), w) for _ in range(n)])
    return r0, (np.abs(null) >= abs(r0)).mean() * (n / (n + 1)) + 1 / (n + 1)


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.clip(q, 0, 1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gmt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-features", type=int, default=30)
    ap.add_argument("--n-perm", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    gene = pd.read_parquet(os.path.join(a.cohort, "gene.parquet"))
    gene.index = gene.index.astype(str)
    ps = pathway_scores(gene, read_gmt(a.gmt))
    pred = pd.read_csv(a.pred, dtype={"PatientID": str}).groupby("PatientID")[["risk", "u"]].mean()
    ct = pd.read_parquet(os.path.join(a.cohort, "ct_mu.parquet"))
    ct.index = ct.index.astype(str)

    ids = sorted(set(ps.index) & set(pred.index) & set(ct.index))
    print(f"{len(ids)} patients with expression + imaging + predictions")
    w = (1 - pred.loc[ids, "u"]).clip(0.05, 1).values

    # choose radiomic features most related to predicted risk (no outcome leakage beyond CV preds)
    rel = ct.loc[ids].corrwith(pred.loc[ids, "risk"], method="spearman").abs().sort_values(ascending=False)
    feats = ["risk"] + list(rel.index[: a.top_features])
    X = pd.concat([pred.loc[ids, ["risk"]], ct.loc[ids, feats[1:]]], axis=1)

    rows = []
    for f in feats:
        for pw in ps.columns:
            r, p = perm_p(X[f].values, ps.loc[ids, pw].values, w, a.n_perm)
            r_unw = wspearman(X[f].values, ps.loc[ids, pw].values, np.ones_like(w))
            rows.append((f, pw, r, r_unw, p))
    res = pd.DataFrame(rows, columns=["feature", "pathway", "rho_weighted", "rho_unweighted", "p"])
    res["q"] = bh(res.p)
    res.sort_values("q").to_csv(os.path.join(a.out, "associations.csv"), index=False)
    res.pivot(index="feature", columns="pathway", values="rho_weighted").to_csv(
        os.path.join(a.out, "heatmap_rho.csv"))
    print(res.sort_values("q").head(20).to_string(index=False))
