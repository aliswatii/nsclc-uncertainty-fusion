"""
Train / evaluate UG-MRF with repeated stratified CV, and optional external test.

    python train.py --cohort cohorts/D1 --out runs/d1_cv --folds 5 --repeats 3
    python train.py --cohort cohorts/D1 --external cohorts/D2 --out runs/d1_to_lung1
    python train.py --cohort cohorts/D1 --out runs/abl_nofuse --fusion mean   # ablation

Ablations via flags: --fusion {ds,mean,concat}, --no-feature-unc, --no-align, --kl 0
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from eval_metrics import auc, c_index, ece_binary, integrated_brier, make_bins, risk_coverage
from models.evidential import (evidential_binary_loss, evidential_surv_loss,
                               patient_uncertainty, risk_score, survival_curve)
from models.ugmrf import UGMRF, alignment_loss

CLIN = ["age", "male", "t_stage", "n_stage", "adeno", "smoker"]


# ------------------------------------------------------------------ data
def load(cohort):
    c = pd.read_csv(os.path.join(cohort, "clinical.csv"), dtype={"PatientID": str}).set_index("PatientID")
    d = {"clin": c}
    for k in ("ct_mu", "ct_sigma", "pet_mu", "pet_sigma", "deep_mu", "deep_sigma", "gene"):
        p = os.path.join(cohort, f"{k}.parquet")
        if os.path.exists(p):
            t = pd.read_parquet(p)
            t.index = t.index.astype(str)
            d[k] = t
    return d


def univariate_c(X, time, event):
    """Vectorised Harrell C of each column of X (n x p) vs survival; returns |C - 0.5| (p,)."""
    X = np.asarray(X, float)
    ev_i = np.where(event == 1)[0]
    comp = (time[None, :] > time[ev_i][:, None])          # (n_ev, n)
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        x = X[:, j]
        d = x[ev_i][:, None] - x[None, :]
        num = ((d > 0) & comp).sum() + 0.5 * ((d == 0) & comp).sum()
        den = comp.sum()
        out[j] = abs(num / den - 0.5) if den else 0.0
    return out


class Prep:
    """Fit-on-train transforms (incl. supervised top-k selection on TRAINING patients only)."""
    def __init__(self, n_genes=1000, k_rad=20, k_gene=50):
        self.n_genes, self.k_rad, self.k_gene = n_genes, k_rad, k_gene

    def _select(self, df, ids, d, k):
        sub = df.reindex(ids).dropna(how="any")
        c = d["clin"].reindex(sub.index)
        if len(sub) < 10 or c["event"].sum() < 3 or k <= 0 or k >= sub.shape[1]:
            return list(df.columns)
        score = univariate_c(sub.values, c["time_days"].values, c["event"].values.astype(int))
        return list(sub.columns[np.argsort(score)[::-1][:k]])

    def fit(self, d, ids):
        self.cols = {}
        for m in ("ct", "pet", "deep"):
            if f"{m}_mu" in d:
                self.cols[m] = self._select(d[f"{m}_mu"], ids, d, self.k_rad)
                mu = d[f"{m}_mu"].reindex(ids)[self.cols[m]]
                self.__dict__[f"{m}_m"] = mu.mean()
                self.__dict__[f"{m}_s"] = mu.std().replace(0, 1)
        if "gene" in d:
            g = d["gene"].reindex(ids).dropna(how="all")
            top = g.var().sort_values(ascending=False).index[: self.n_genes]
            top = self._select(g[top], ids, d, self.k_gene)
            self.genes = list(top)
            self.g_m, self.g_s = g[top].mean(), g[top].std().replace(0, 1)
        cl = d["clin"].reindex(ids)[CLIN]
        self.c_m, self.c_s = cl.mean(), cl.std().replace(0, 1)
        return self

    def transform(self, d, ids, mods):
        B = len(ids)
        out, present = {}, []
        for m in mods:
            if m in ("ct_rad", "pet_rad"):
                k = m.split("_")[0]
                if f"{k}_mu" in d:
                    # reindex columns: an external cohort may lack some robust features
                    mu = d[f"{k}_mu"].reindex(index=ids, columns=self.cols[k])
                    sd = d[f"{k}_sigma"].reindex(index=ids, columns=self.cols[k])
                    pres = mu.notna().mean(axis=1).values > 0.8
                    m_, s_ = self.__dict__[f"{k}_m"], self.__dict__[f"{k}_s"]
                    z = ((mu - m_) / s_).fillna(0).values
                    ls = np.log((sd / s_).fillna(1).values + 1e-3)
                else:
                    n = len(self.cols[k])
                    z, ls, pres = np.zeros((B, n)), np.zeros((B, n)), np.zeros(B, bool)
                out[m + "_mu"] = torch.tensor(z, dtype=torch.float32)
                out[m + "_logsig"] = torch.tensor(ls, dtype=torch.float32)
            elif m == "gene":
                if "gene" in d:
                    g = d["gene"].reindex(ids).reindex(columns=self.genes)
                    pres = g.notna().mean(axis=1).values > 0.5
                    z = ((g - self.g_m) / self.g_s).fillna(0).values
                else:
                    z, pres = np.zeros((B, len(self.genes))), np.zeros(B, bool)
                out["gene"] = torch.tensor(z, dtype=torch.float32)
            elif m == "clin":
                cl = d["clin"].reindex(ids)[CLIN]
                pres = np.ones(B, bool)
                out["clin"] = torch.tensor(((cl - self.c_m) / self.c_s).fillna(0).values, dtype=torch.float32)
            present.append(pres)
        out["present"] = torch.tensor(np.stack(present, 1), dtype=torch.bool)
        c = d["clin"].reindex(ids)
        out["time"] = c["time_days"].values
        out["event"] = c["event"].values.astype(int)
        y = c[["egfr", "kras"]].values.astype(float)
        out["mut_y"] = torch.tensor(np.nan_to_num(y), dtype=torch.float32)
        out["mut_mask"] = torch.tensor(~np.isnan(y), dtype=torch.float32)
        return out


def dims_from(prep, d):
    return {"n_ct": len(prep.cols.get("ct", [])), "n_pet": len(prep.cols.get("pet", [])),
            "n_gene": len(getattr(prep, "genes", [])) if "gene" in d else 0, "n_clin": len(CLIN)}


# ------------------------------------------------------------------ training
def baseline_fuse(per_mod, present, mode):
    """Ablation: average evidence of present modalities instead of Dempster fusion."""
    ep = torch.stack([v[0] for v in per_mod.values()], 1)
    en = torch.stack([v[1] for v in per_mod.values()], 1)
    p = present.float().unsqueeze(-1)
    return (ep * p).sum(1) / p.sum(1).clamp_min(1), (en * p).sum(1) / p.sum(1).clamp_min(1)


def baseline_hazard(bin_idx, event, K):
    """Discrete-time KM hazard per interval from TRAINING patients: deaths in k / at risk at start of k
    (censored patients count as surviving their censoring interval, as in the loss)."""
    h = np.zeros(K)
    for k in range(K):
        at_risk = (bin_idx >= k).sum()
        deaths = ((bin_idx == k) & (event == 1)).sum()
        h[k] = deaths / at_risk if at_risk else 0.0
    return np.clip(h, 0.01, 0.5)


def train_member(d, tr, edges, args, seed):
    """One ensemble member: own inner train/validation split, own in-fold feature selection,
    early stopping on the validation loss."""
    import copy
    from sklearn.model_selection import train_test_split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ev_all = d["clin"].reindex(tr)["event"].values
    tr_in, va = train_test_split(list(tr), test_size=args.val_frac, stratify=ev_all, random_state=seed)
    prep = Prep(args.n_genes, args.k_rad, args.k_gene).fit(d, tr_in)
    model = UGMRF(dims_from(prep, d), args.bins, d=args.dim, p=args.dropout,
                  trust=not args.no_trust, clin_linear=not args.clin_mlp)
    Xtr = prep.transform(d, tr_in, model.mods)
    Xva = prep.transform(d, va, model.mods)
    bin_tr = np.clip(np.searchsorted(edges, Xtr["time"], side="right") - 1, 0, args.bins - 1)
    bin_va = np.clip(np.searchsorted(edges, Xva["time"], side="right") - 1, 0, args.bins - 1)
    decay = [p_ for n_, p_ in model.named_parameters() if n_ != "trust_logit"]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": [model.trust_logit], "weight_decay": 0.0}], lr=args.lr)
    bt, ev = torch.tensor(bin_tr), torch.tensor(Xtr["event"])
    bv, evv = torch.tensor(bin_va), torch.tensor(Xva["event"])
    base_h = torch.tensor(baseline_hazard(bin_tr, Xtr["event"], args.bins), dtype=torch.float32)
    mk = Xtr["mut_mask"].numpy().astype(bool)
    yy = Xtr["mut_y"].numpy()
    prev = [float(yy[mk[:, j], j].mean()) if mk[:, j].any() else 0.5 for j in range(yy.shape[1])]
    base_mut = torch.tensor(np.clip(prev, 0.05, 0.95), dtype=torch.float32)
    if args.no_base_rate:
        base_h, base_mut = torch.tensor(0.5), torch.tensor(0.5)
    drop_idx = [i for i, m in enumerate(model.mods) if m != "clin"]

    def fused_of(o, present):
        return o["fused"] if args.fusion == "ds" else baseline_fuse(o["per_mod"], present, args.fusion)

    def val_loss():
        model.eval()
        with torch.no_grad():
            o = model(Xva, sample=False)
            return float(evidential_surv_loss(*fused_of(o, Xva["present"]), bv, evv, 0.0, base_h))

    n = len(tr_in)
    best, best_state, best_ep, bad = np.inf, None, 0, 0
    for ep in range(args.epochs):
        model.train()
        kl = args.kl * min(1.0, ep / max(1, args.epochs // 4))
        perm = torch.randperm(n)
        for s0 in range(0, n, args.bs):
            idx = perm[s0:s0 + args.bs]
            if len(idx) < 4:
                continue
            batch = {k: (v[idx] if torch.is_tensor(v) else v) for k, v in Xtr.items()}
            if args.mod_drop > 0:
                pres = batch["present"].clone()
                drop = torch.from_numpy(rng.random((len(idx), len(drop_idx))) < args.mod_drop)
                pres[:, drop_idx] &= ~drop
                batch["present"] = pres
            o = model(batch, sample=not args.no_feature_unc)
            loss = 0.0
            for m, (p_, n_) in o["per_mod"].items():
                pres_m = batch["present"][:, model.mods.index(m)]
                if pres_m.any():
                    loss = loss + evidential_surv_loss(p_[pres_m], n_[pres_m], bt[idx][pres_m], ev[idx][pres_m],
                                                       kl, base_h)
            loss = loss + evidential_surv_loss(*fused_of(o, batch["present"]), bt[idx], ev[idx], kl, base_h)
            loss = loss + args.w_mut * evidential_binary_loss(*o["mut"], batch["mut_y"], batch["mut_mask"], kl,
                                                              base_mut)
            if "z_gene" in o and not args.no_align:
                gi = model.mods.index("gene")
                ge_p, ge_n = o["per_mod"]["gene"]
                gconf = (1 - (2.0 / (ge_p + ge_n + 2)).mean(1)).detach()
                loss = loss + args.w_align * alignment_loss(o["z_img"], o["z_gene"], batch["present"][:, gi], gconf)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if (ep + 1) % 5 == 0 and ep + 1 >= args.min_epochs:
            vl = val_loss()
            if vl < best - 1e-4:
                best, best_state, best_ep, bad = vl, copy.deepcopy(model.state_dict()), ep + 1, 0
            else:
                bad += 1
                if bad >= args.patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"prep": prep, "model": model, "base_h": base_h, "base_mut": base_mut, "best_ep": best_ep,
            "fused_of": fused_of}


def predict_ensemble(members, dd, ids):
    """Average the members: risk, survival curve, evidential uncertainty, mutation probability;
    the spread of member risks is the epistemic (ensemble) uncertainty."""
    R, S, U, MP, MU, PER, TR = [], [], [], [], [], {}, []
    for mb in members:
        model, prep, base_h, base_mut = mb["model"], mb["prep"], mb["base_h"], mb["base_mut"]
        X = prep.transform(dd, ids, model.mods)
        model.eval()
        with torch.no_grad():
            o = model(X, sample=False)
            fused = mb["fused_of"](o, X["present"])
            R.append(risk_score(*fused, base_h).numpy())
            S.append(survival_curve(*fused, base_h).numpy())
            U.append(patient_uncertainty(o["u"], *fused, base_h).numpy())
            MP.append(((o["mut"][0] + 2 * base_mut) / (o["mut"][0] + o["mut"][1] + 2)).numpy())
            MU.append(o["mut_u"].numpy())
            for m in model.mods:
                PER.setdefault(m, []).append(risk_score(*o["per_mod"][m], base_h).numpy())
            TR.append(o["trust"].numpy())
    R = np.stack(R)
    risk, risk_sd = R.mean(0), R.std(0)
    u = np.mean(U, 0)
    mp, mu = np.mean(MP, 0), np.mean(MU, 0)
    df = pd.DataFrame({"PatientID": ids, "time": X["time"], "event": X["event"], "risk": risk, "u": u,
                       "risk_sd": risk_sd, "p_egfr": mp[:, 0], "p_kras": mp[:, 1],
                       "u_egfr": mu[:, 0], "u_kras": mu[:, 1]})
    # combined uncertainty: evidential (aleatoric-ish) + ensemble disagreement (epistemic), rank-averaged
    df["u_total"] = (pd.Series(u).rank(pct=True) + pd.Series(risk_sd).rank(pct=True)).values / 2
    for m, v in PER.items():
        df[f"risk_{m}"] = np.mean(v, 0)
        df[f"has_{m}"] = X["present"][:, members[0]["model"].mods.index(m)].numpy()
    y, mk = X["mut_y"].numpy(), X["mut_mask"].numpy()
    df["egfr"] = np.where(mk[:, 0] > 0, y[:, 0], np.nan)
    df["kras"] = np.where(mk[:, 1] > 0, y[:, 1], np.nan)
    trust = dict(zip(members[0]["model"].mods, np.mean(TR, 0).round(3)))
    return df, np.mean(S, 0), trust


def run_fold(d, tr, te, args, d_ext=None):
    c = d["clin"].reindex(tr)
    edges, _ = make_bins(c["time_days"].values, c["event"].values, args.bins)  # common bins for all members
    members = [train_member(d, tr, edges, args, args.seed * 10 + k) for k in range(args.n_ens)]
    args._best_ep = float(np.mean([mb["best_ep"] for mb in members]))
    args._best_val = float("nan")
    res = predict_ensemble(members, d, list(te))
    ext = predict_ensemble(members, d_ext, list(d_ext["clin"].index)) if d_ext is not None else None
    args._trust = res[2]
    Xtr = {"time": c["time_days"].values, "event": c["event"].values}
    return res[:2], (ext[:2] if ext else None), edges, Xtr


def summarise(df, S, edges, tr_time=None, tr_event=None):
    t, e = df.time.values, df.event.values
    m = {"n": len(df), "c_index": c_index(t, e, df.risk.values),
         "ibs": integrated_brier(t, e, S, edges, tr_time, tr_event),
         "risk_coverage": {str(k): v for k, v in risk_coverage(t, e, df.risk.values, df.u.values).items()}}
    if "u_total" in df:
        m["risk_coverage_total"] = {str(k): v for k, v in
                                    risk_coverage(t, e, df.risk.values, df.u_total.values).items()}
    for g in ("egfr", "kras"):
        ok = df[g].notna()
        if ok.sum() > 5 and df.loc[ok, g].nunique() == 2:
            m[f"auc_{g}"] = auc(df.loc[ok, g], df.loc[ok, f"p_{g}"])
            m[f"ece_{g}"] = ece_binary(df.loc[ok, f"p_{g}"], df.loc[ok, g])
    for c in [c for c in df.columns if c.startswith("risk_") and c.replace("risk_", "has_") in df.columns]:
        ok = df[c.replace("risk_", "has_")].astype(bool)
        if ok.sum() > 10:
            m[f"c_{c[5:]}"] = c_index(t[ok], e[ok], df.loc[ok, c].values)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--external")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--kl", type=float, default=0.1)
    ap.add_argument("--w-mut", type=float, default=0.5)
    ap.add_argument("--w-align", type=float, default=0.2)
    ap.add_argument("--n-genes", type=int, default=1000)
    ap.add_argument("--k-rad", type=int, default=20, help="top-k CT/PET features selected inside each fold")
    ap.add_argument("--k-gene", type=int, default=50, help="top-k genes selected inside each fold")
    ap.add_argument("--val-frac", type=float, default=0.2, help="inner validation split for early stopping")
    ap.add_argument("--patience", type=int, default=8, help="early stopping patience (x5 epochs)")
    ap.add_argument("--mod-drop", type=float, default=0.3, help="modality dropout probability in training")
    ap.add_argument("--n-ens", type=int, default=5, help="ensemble members per fold (each with own early-stopping split)")
    ap.add_argument("--min-epochs", type=int, default=20)
    ap.add_argument("--endpoint", choices=["os", "rfs"], default="os", help="overall or recurrence-free survival")
    ap.add_argument("--no-trust", action="store_true", help="ablation: no learned modality trust (discounting)")
    ap.add_argument("--clin-mlp", action="store_true", help="ablation: MLP instead of linear clinical encoder")
    ap.add_argument("--fusion", choices=["ds", "mean"], default="ds")
    ap.add_argument("--no-feature-unc", action="store_true")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--no-base-rate", action="store_true", help="ablation: uniform prior (base rate 0.5)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="quick pipeline test: 2 folds, 1 repeat, 3 epochs")
    args = ap.parse_args()
    if args.smoke:
        args.folds, args.repeats, args.epochs, args.n_ens, args.min_epochs = 2, 1, 10, 2, 5
    os.makedirs(args.out, exist_ok=True)

    d = load(args.cohort)
    d_ext = load(args.external) if args.external else None
    if args.endpoint == "rfs":
        for dd in [x for x in (d, d_ext) if x is not None and "rfs_time" in x["clin"]]:
            dd["clin"]["time_days"], dd["clin"]["event"] = dd["clin"]["rfs_time"], dd["clin"]["rfs_event"]
            dd["clin"] = dd["clin"][dd["clin"]["time_days"] > 0]
    print(f"endpoint={args.endpoint}: {len(d['clin'])} patients, {int(d['clin']['event'].sum())} events, "
          f"ensemble of {args.n_ens} per fold", flush=True)
    ids = np.array(d["clin"].index)
    ev = d["clin"]["event"].values
    allm, preds = [], []
    if d_ext is not None:  # train on everything, test externally
        res, ext, edges, Xtr = run_fold(d, list(ids), list(ids[:5]), args, d_ext)
        df, S = ext
        m = summarise(df, S, edges, Xtr["time"], Xtr["event"])
        df.to_csv(os.path.join(args.out, "external_predictions.csv"), index=False)
        json.dump(m, open(os.path.join(args.out, "external_metrics.json"), "w"), indent=2)
        print(json.dumps(m, indent=2))
        return
    for r in range(args.repeats):
        skf = StratifiedKFold(args.folds, shuffle=True, random_state=r)
        for f, (a, b) in enumerate(skf.split(ids, ev)):
            args.seed = 100 * r + f
            (df, S), _, edges, Xtr = run_fold(d, list(ids[a]), list(ids[b]), args)
            m = summarise(df, S, edges, Xtr["time"], Xtr["event"])
            m.update(repeat=r, fold=f, best_epoch=args._best_ep, **{f"trust_{k}": v for k, v in args._trust.items()})
            allm.append(m)
            df["repeat"], df["fold"] = r, f
            preds.append(df)
            print(f"r{r} f{f}  C={m['c_index']:.3f}  IBS={m['ibs']:.3f}  (mean stop epoch {args._best_ep:.0f}, "
                  f"trust {args._trust})", flush=True)
    pd.concat(preds).to_csv(os.path.join(args.out, "cv_predictions.csv"), index=False)
    flat = pd.json_normalize(allm)
    flat.to_csv(os.path.join(args.out, "cv_metrics.csv"), index=False)
    num = flat.select_dtypes("number").drop(columns=["repeat", "fold"], errors="ignore")
    summ = pd.DataFrame({"mean": num.mean(), "sd": num.std()})
    summ.to_csv(os.path.join(args.out, "cv_summary.csv"))
    print(summ.round(3))


if __name__ == "__main__":
    main()
