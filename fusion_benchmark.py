"""
Fusion benchmark: same folds, same in-fold feature selection, several fusion strategies.

Methods (risk score per test patient; C-index per fold):
  cox_clin         clinical Cox (reference)
  early_concat     Cox on all modalities concatenated (missing -> training mean)
  late_fusion      mean of z-scored unimodal Cox risks over available modalities
  stacking         Cox meta-model on out-of-fold unimodal risks (+ presence indicators)
  tensor_fusion    Cox on the outer product of [1, PCA-4] modality embeddings (interactions)
  cross_attention  small transformer over modality tokens (masked for missing), Cox loss,
                   inner-validation early stopping, 3-model ensemble   (needs torch)
  UG-EF (ours)     uncertainty-guided expert fusion:
                     expert m = linear Cox on modality m
                     per-patient variance v_m = bootstrap variance (model uncertainty)
                                              + beta^T diag(sigma^2) beta (feature uncertainty
                                                from the perturbation radiomics)
                     reliability rho_m = out-of-fold |C - 0.5| of expert m inside the training fold
                     weight w_m = rho_m / (v_m / median_train(v_m))   -> per-patient gating
                     fused risk = sum w_m z_m / sum w_m ; fused uncertainty U = 1 / sum w_m
  UG-EF ablations: ugef_no_patient_unc (w = rho), ugef_no_reliability (w = 1/v)

    python fusion_benchmark.py --cohort "D:\\Lung Cancer\\data\\cohorts\\D1" --out "...\\runs\\fusion_os" --endpoint os
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, train_test_split

from baselines import cox_fit, matrices
from eval_metrics import c_index, risk_coverage
from train import Prep, load


# ------------------------------------------------------------------ helpers
def sigma_matrix(prep, d, ids, mod):
    """Feature-perturbation SD in the standardised units of the expert (0 if not available)."""
    key = {"ct": "ct", "pet": "pet", "deep": "deep"}.get(mod)
    if key is None or f"{key}_sigma" not in d:
        return None
    sd = d[f"{key}_sigma"].reindex(index=ids, columns=prep.cols[key])
    return (sd / prep.__dict__[f"{key}_s"]).fillna(0).values


def zscore(train_risk, risk):
    m, s = train_risk.mean(), train_risk.std() + 1e-9
    return (risk - m) / s, s


def oof_risks(Mtr, t, e, l2, folds=5, seed=0):
    """Out-of-fold unimodal Cox risks inside the training fold (for stacking + reliability)."""
    n = len(t)
    out = {m: np.full(n, np.nan) for m in Mtr}
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for a, b in skf.split(np.zeros(n), e):
        for m, (X, p) in Mtr.items():
            pa = np.zeros(n, bool); pa[a] = True
            pa &= p
            if pa.sum() < 10 or e[pa].sum() < 3:
                continue
            beta = cox_fit(X[pa], t[pa], e[pa], l2)
            r_tr = X[pa] @ beta
            pb = np.zeros(n, bool); pb[b] = True
            pb &= p
            out[m][pb] = zscore(r_tr, X[pb] @ beta)[0]
    return out


# ------------------------------------------------------------------ cross-attention (torch)
def cross_attention_risk(Mtr, t, e, Mte, seed, d_model=16, epochs=300, n_ens=3):
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return None
    mods = list(Mtr)

    class Net(nn.Module):
        def __init__(self, dims):
            super().__init__()
            self.proj = nn.ModuleList([nn.Sequential(nn.Dropout(0.2), nn.Linear(k, d_model)) for k in dims])
            self.mod_emb = nn.Parameter(torch.zeros(len(dims), d_model))
            layer = nn.TransformerEncoderLayer(d_model, nhead=2, dim_feedforward=32, dropout=0.2,
                                               batch_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=1)
            self.head = nn.Linear(d_model, 1)

        def forward(self, xs, pres):
            tok = torch.stack([self.proj[i](x) + self.mod_emb[i] for i, x in enumerate(xs)], 1)
            h = self.enc(tok, src_key_padding_mask=~pres)
            pm = pres.float().unsqueeze(-1)
            return self.head((h * pm).sum(1) / pm.sum(1).clamp_min(1)).squeeze(-1)

    def cox_loss(r, t_, e_):
        o = torch.argsort(t_, descending=True)
        r, e_ = r[o], e_[o]
        return -((r - torch.logcumsumexp(r, 0)) * e_).sum() / e_.sum().clamp_min(1)

    def tens(M, idx=None):
        xs = [torch.tensor(M[m][0] if idx is None else M[m][0][idx], dtype=torch.float32) for m in mods]
        pres = torch.tensor(np.stack([M[m][1] if idx is None else M[m][1][idx] for m in mods], 1))
        return xs, pres

    preds = []
    for k in range(n_ens):
        torch.manual_seed(seed * 10 + k)
        tr, va = train_test_split(np.arange(len(t)), test_size=0.2, stratify=e, random_state=seed * 10 + k)
        net = Net([Mtr[m][0].shape[1] for m in mods])
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        xs, pr = tens(Mtr, tr)
        xv, pv = tens(Mtr, va)
        tt, ee = torch.tensor(t[tr], dtype=torch.float32), torch.tensor(e[tr], dtype=torch.float32)
        tv, ev = torch.tensor(t[va], dtype=torch.float32), torch.tensor(e[va], dtype=torch.float32)
        best, state, bad = np.inf, None, 0
        for ep in range(epochs):
            net.train()
            loss = cox_loss(net(xs, pr), tt, ee)
            opt.zero_grad(); loss.backward(); opt.step()
            if ep % 5 == 4:
                net.eval()
                with torch.no_grad():
                    vl = float(cox_loss(net(xv, pv), tv, ev))
                if vl < best - 1e-4:
                    best, state, bad = vl, {k_: v.clone() for k_, v in net.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad >= 10:
                        break
        if state:
            net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            xt, pt = tens(Mte)
            r = net(xt, pt).numpy()
            r_tr = net(*tens(Mtr)).numpy()
        preds.append(zscore(r_tr, r)[0])
    return np.mean(preds, 0)


# ------------------------------------------------------------------ main
def run_fold(d, tr, te, a, seed):
    prep = Prep(1000, a.k_rad, a.k_gene).fit(d, tr)
    Mtr, Mte = matrices(prep, d, tr), matrices(prep, d, te)
    if "deep_mu" in d:  # FMCIB deep CT features as an extra modality
        for M, ids in ((Mtr, tr), (Mte, te)):
            mu = d["deep_mu"].reindex(index=ids, columns=prep.cols["deep"])
            M["deep"] = (((mu - prep.deep_m) / prep.deep_s).fillna(0).values, mu.notna().mean(axis=1).values > 0.8)
    ctr, cte = d["clin"].reindex(tr), d["clin"].reindex(te)
    t, e = ctr["time_days"].values, ctr["event"].values.astype(int)
    tt, et = cte["time_days"].values, cte["event"].values.astype(int)
    rng = np.random.default_rng(seed)
    row, extra = {}, {}

    # --- unimodal experts (full training fold) + bootstrap variance + feature-uncertainty variance
    Z, V, P = {}, {}, {}
    for m, (X, p) in Mtr.items():
        if p.sum() < 10 or e[p].sum() < 3:
            continue
        beta = cox_fit(X[p], t[p], e[p], a.l2)
        z_te, s = zscore(X[p] @ beta, Mte[m][0] @ beta)
        z_tr = zscore(X[p] @ beta, X @ beta)[0]
        boots_te, boots_tr = [], []
        idx_p = np.where(p)[0]
        for _ in range(a.n_boot):
            bi = rng.choice(idx_p, len(idx_p), replace=True)
            if e[bi].sum() < 3:
                continue
            bb = cox_fit(X[bi], t[bi], e[bi], a.l2)
            boots_te.append(zscore(X[p] @ bb, Mte[m][0] @ bb)[0])
            boots_tr.append(zscore(X[p] @ bb, X @ bb)[0])
        v_te = np.var(boots_te, 0) + 1e-6
        v_tr = np.var(boots_tr, 0) + 1e-6
        S_te, S_tr = sigma_matrix(prep, d, te, m), sigma_matrix(prep, d, tr, m)
        if S_te is not None:  # delta method: var(x^T beta) from per-feature perturbation SD
            v_te = v_te + (S_te ** 2) @ (beta ** 2) / s ** 2
            v_tr = v_tr + (S_tr ** 2) @ (beta ** 2) / s ** 2
        Z[m] = np.where(Mte[m][1], z_te, np.nan)
        V[m] = (v_te, np.median(v_tr[p]))
        P[m] = Mte[m][1]
        pte = Mte[m][1]
        if pte.sum() >= 5 and et[pte].sum() >= 2:
            row[f"expert_{m}"] = c_index(tt[pte], et[pte], z_te[pte])
    row["cox_clin"] = row.get("expert_clin", np.nan)

    # --- early fusion
    Xtr_c = np.hstack([Mtr[m][0] for m in Mtr])
    Xte_c = np.hstack([Mte[m][0] for m in Mte])
    row["early_concat"] = c_index(tt, et, Xte_c @ cox_fit(Xtr_c, t, e, a.l2))

    # --- late fusion
    Zs = np.vstack([Z[m] for m in Z])
    row["late_fusion"] = c_index(tt, et, np.nanmean(Zs, 0))

    # --- reliability from out-of-fold experts (inside the training fold) -> stacking + UG-EF
    oof = oof_risks(Mtr, t, e, a.l2, seed=seed)
    rho = {}
    for m in Z:
        ok = ~np.isnan(oof[m])
        rho[m] = max(abs(c_index(t[ok], e[ok], oof[m][ok]) - 0.5), 0.01) if ok.sum() > 10 else 0.01
    extra["rho"] = rho
    S_tr = np.column_stack([np.nan_to_num(oof[m]) for m in Z] + [(~np.isnan(oof[m])).astype(float) for m in Z])
    S_te = np.column_stack([np.nan_to_num(Z[m]) for m in Z] + [P[m].astype(float) for m in Z])
    row["stacking"] = c_index(tt, et, S_te @ cox_fit(S_tr, t, e, a.l2))

    # --- tensor fusion: outer product of [1, PCA-k] embeddings across modalities
    embs_tr, embs_te = [], []
    for m in Mtr:
        X, p = Mtr[m]
        k = min(a.tensor_k, X.shape[1])
        pca = PCA(k, random_state=seed).fit(X[p]) if X.shape[1] > k else None
        f = (lambda A: pca.transform(A)) if pca else (lambda A: A)
        h_tr = np.where(p[:, None], f(X), 0.0)
        h_te = np.where(Mte[m][1][:, None], f(Mte[m][0]), 0.0)
        sd = h_tr[p].std(0) + 1e-9
        embs_tr.append(np.hstack([np.ones((len(h_tr), 1)), h_tr / sd]))
        embs_te.append(np.hstack([np.ones((len(h_te), 1)), h_te / sd]))

    def outer(embs):
        out = embs[0]
        for h in embs[1:]:
            out = np.einsum("ni,nj->nij", out, h).reshape(len(out), -1)
        return out[:, 1:]  # drop the constant term
    T_tr, T_te = outer(embs_tr), outer(embs_te)
    row["tensor_fusion"] = c_index(tt, et, T_te @ cox_fit(T_tr, t, e, a.l2 * a.tensor_l2_mult))

    # --- cross-attention transformer
    if not a.no_attention:
        r = cross_attention_risk(Mtr, t, e, Mte, seed)
        if r is not None:
            row["cross_attention"] = c_index(tt, et, r)

    # --- UG-EF (ours) + ablations
    def ugef(use_patient_unc=True, use_rel=True):
        num = np.zeros(len(tt)); den = np.zeros(len(tt))
        for m in Z:
            v, vmed = V[m]
            w = (rho[m] if use_rel else 1.0) / ((v / vmed) if use_patient_unc else 1.0)
            w = np.where(P[m], w, 0.0)
            num += w * np.nan_to_num(Z[m]); den += w
        return num / np.maximum(den, 1e-9), 1.0 / np.maximum(den, 1e-9)
    r, U = ugef()
    row["UG-EF (ours)"] = c_index(tt, et, r)
    row["ugef_no_patient_unc"] = c_index(tt, et, ugef(use_patient_unc=False)[0])
    row["ugef_no_reliability"] = c_index(tt, et, ugef(use_rel=False)[0])
    for cov, c in risk_coverage(tt, et, r, U).items():
        row[f"ugef_cov_{cov}"] = c
    pred = pd.DataFrame({"PatientID": te, "time": tt, "event": et, "risk": r, "U": U})
    return row, extra, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", choices=["os", "rfs"], default="os")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--k-rad", type=int, default=20)
    ap.add_argument("--k-gene", type=int, default=50)
    ap.add_argument("--l2", type=float, default=5.0)
    ap.add_argument("--n-boot", type=int, default=20)
    ap.add_argument("--tensor-k", type=int, default=4)
    ap.add_argument("--tensor-l2-mult", type=float, default=10.0)
    ap.add_argument("--no-attention", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.folds, a.repeats, a.n_boot = 2, 1, 3
    os.makedirs(a.out, exist_ok=True)
    d = load(a.cohort)
    if a.endpoint == "rfs":
        d["clin"]["time_days"], d["clin"]["event"] = d["clin"]["rfs_time"], d["clin"]["rfs_event"]
        d["clin"] = d["clin"][d["clin"]["time_days"] > 0]
    ids = np.array(d["clin"].index)
    ev = d["clin"]["event"].values
    print(f"endpoint={a.endpoint}: {len(ids)} patients, {int(ev.sum())} events; modalities: "
          f"{[k for k in d if k != 'clin']}", flush=True)
    rows, rhos, preds = [], [], []
    for r in range(a.repeats):
        skf = StratifiedKFold(a.folds, shuffle=True, random_state=r)
        for f, (i_tr, i_te) in enumerate(skf.split(ids, ev)):
            row, extra, pred = run_fold(d, list(ids[i_tr]), list(ids[i_te]), a, seed=100 * r + f)
            row.update(repeat=r, fold=f); rows.append(row)
            rhos.append({"repeat": r, "fold": f, **extra["rho"]})
            pred["repeat"], pred["fold"] = r, f; preds.append(pred)
            keys = ["cox_clin", "late_fusion", "stacking", "cross_attention", "tensor_fusion", "UG-EF (ours)"]
            print(f"r{r} f{f}  " + "  ".join(f"{k}={row[k]:.3f}" for k in keys if k in row), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "fusion_metrics.csv"), index=False)
    pd.DataFrame(rhos).to_csv(os.path.join(a.out, "reliability.csv"), index=False)
    pd.concat(preds).to_csv(os.path.join(a.out, "ugef_predictions.csv"), index=False)

    order = ["UG-EF (ours)", "ugef_no_patient_unc", "ugef_no_reliability", "late_fusion", "stacking",
             "cross_attention", "tensor_fusion", "early_concat", "cox_clin"] + \
            sorted(c for c in df if c.startswith("expert_"))
    lines = []
    for c in [c for c in order if c in df]:
        s = f"{c:22s} {df[c].mean():.3f} ± {df[c].std():.3f}"
        if c != "late_fusion" and "late_fusion" in df:
            mm = df[[c, "late_fusion"]].dropna()
            if len(mm) > 5 and (mm[c] - mm.late_fusion).abs().sum() > 0:
                s += f"   vs late fusion {mm[c].mean() - mm.late_fusion.mean():+.3f} (p={wilcoxon(mm[c], mm.late_fusion).pvalue:.3f})"
        lines.append(s)
    cov = [c for c in df if c.startswith("ugef_cov_")]
    lines.append("UG-EF selective prediction (C-index on most confident fraction): " +
                 ", ".join(f"{c.split('_')[-1]}: {df[c].mean():.3f}" for c in cov))
    rel = pd.DataFrame(rhos).drop(columns=["repeat", "fold"]).mean().round(3).to_dict()
    lines.append(f"learned modality reliability (|C-0.5| out-of-fold): {rel}")
    txt = f"\n=== Fusion benchmark, endpoint {a.endpoint.upper()} (C-index, mean ± sd over {len(df)} folds) ===\n" + "\n".join(lines)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
