"""
Clinical-utility analysis and Figure 4 from the per-patient out-of-fold predictions of fusion_v2.py.

Inputs : <root>/runs/fusion2_os/predictions.csv and <root>/runs/fusion2_rfs/predictions.csv
         (each patient is a test patient once per repeat; risks are z-scored with training-fold statistics)
Outputs: <root>/runs/clinical_utility/summary.txt, ci_table.csv, td_auc.csv, km_groups.csv
         <fig>/Fig4_clinical_utility.{pdf,tiff,png}

  1. C-index with 95% bootstrap CI (1000 patient-level resamples; pooled out-of-fold C averaged over the
     3 repeats) and paired bootstrap difference vs the clinical model.
  2. Risk groups: a test patient is "high risk" when its risk exceeds the median of the training-fold
     out-of-fold risk (threshold never sees test data). Kaplan-Meier, log-rank test, hazard ratio (Cox).
  3. Time-dependent AUC (cumulative/dynamic, Uno IPCW) at 1, 2, 3 years and over time.

    python clinical_utility.py [--root "D:\\Lung Cancer\\data"] [--fig "D:\\Lung Cancer\\paper\\figures"]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2, norm  # noqa: E402

from make_figures import BLACK, BLUE, GREY, MM, ORANGE, panel, save, style  # noqa: E402

YEAR = 365.25
NAMES = {"late_fusion_tuned": "Multimodal late fusion", "expert_clin": "Clinical", "expert_pet": "PET radiomics",
         "expert_ct": "CT radiomics", "expert_deep": "FMCIB (deep CT)", "expert_gene": "RNA-seq"}


# ---------------------------------------------------------------- metrics
def cidx(t, e, r):
    """Vectorised Harrell C (ties in risk count 1/2)."""
    ev = e == 1
    comp = t[None, :] > t[ev][:, None]
    d = r[ev][:, None] - r[None, :]
    den = comp.sum()
    return (((d > 0) & comp).sum() + 0.5 * ((d == 0) & comp).sum()) / den if den else np.nan


def km(t, e):
    ts = np.unique(t[e == 1])
    s, S, nr = 1.0, [], []
    for x in ts:
        n = (t >= x).sum(); d = ((t == x) & (e == 1)).sum()
        s *= 1 - d / n; S.append(s); nr.append(n)
    return ts, np.array(S)


def logrank(t, e, g):
    """Two-group log-rank test -> (chi2, p)."""
    O = V = Ex = 0.0
    for x in np.unique(t[e == 1]):
        at = t >= x; n = at.sum(); n1 = (at & g).sum()
        d = ((t == x) & (e == 1)).sum(); d1 = ((t == x) & (e == 1) & g).sum()
        O += d1; Ex += d * n1 / n
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    st = (O - Ex) ** 2 / V if V > 0 else 0.0
    return st, chi2.sf(st, 1)


def cox_binary(t, e, x):
    """Univariate Cox (Breslow) for a 0/1 covariate by Newton -> HR, 95% CI, Wald p."""
    o = np.argsort(-t); t, e, x = t[o], e[o], x[o].astype(float)
    b = 0.0
    for _ in range(50):
        w = np.exp(b * x); cs = np.cumsum(w); cx = np.cumsum(w * x)
        m = cx / cs
        g = np.sum(e * (x - m)); h = np.sum(e * (m - m ** 2))
        if h <= 0:
            break
        step = g / h; b += step
        if abs(step) < 1e-9:
            break
    se = 1 / np.sqrt(h) if h > 0 else np.nan
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), 2 * norm.sf(abs(b / se))


def censor_surv(t, e):
    ts, S = km(t, 1 - e)

    def G(x):
        i = np.searchsorted(ts, x, side="left") - 1  # G(x-)
        return np.clip(np.where(i < 0, 1.0, S[np.clip(i, 0, None)]), 0.05, None)
    return G


def td_auc(t, e, r, tau, G):
    """Cumulative/dynamic AUC at time tau with IPCW weights (Uno et al. 2007)."""
    case = (t <= tau) & (e == 1); ctrl = t > tau
    if case.sum() < 2 or ctrl.sum() < 2:
        return np.nan
    w = 1 / G(t[case])
    d = r[case][:, None] - r[ctrl][None, :]
    num = (w[:, None] * ((d > 0) + 0.5 * (d == 0))).sum()
    return num / (w.sum() * ctrl.sum())


# ---------------------------------------------------------------- analysis
def per_repeat(P, col):
    """List of (t, e, r, thr, patient ids) per repeat, restricted to patients with this model's prediction."""
    out = []
    for _, p in P.groupby("repeat"):
        p = p[p[col].notna()]
        out.append((p["time"].values.astype(float), p["event"].values.astype(int), p[col].values,
                    p[f"thr_{col}"].values, p["PatientID"].astype(str).values))
    return out


def boot_c(P, cols, B=1000, seed=0):
    """Pooled OOF C per repeat, averaged; bootstrap over patients (same resample for all models -> paired)."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(P["PatientID"].astype(str).unique()))
    reps = {c: per_repeat(P, c) for c in cols}
    point = {c: np.mean([cidx(t, e, r) for t, e, r, _, _ in reps[c]]) for c in cols}
    draws = {c: [] for c in cols}
    for _ in range(B):
        cnt = pd.Series(rng.choice(ids, len(ids)), dtype=str).value_counts()
        for c in cols:
            vals = []
            for t, e, r, _, pid in reps[c]:
                k = cnt.reindex(pid).fillna(0).astype(int).values
                idx = np.repeat(np.arange(len(pid)), k)
                if e[idx].sum() >= 2:
                    vals.append(cidx(t[idx], e[idx], r[idx]))
            draws[c].append(np.nanmean(vals) if vals else np.nan)
    return point, {c: np.array(v) for c, v in draws.items()}


def risk_groups(P, col, repeat=0):
    p = P[(P["repeat"] == repeat) & P[col].notna()]
    t, e = p["time"].values.astype(float), p["event"].values.astype(int)
    g = p[col].values > p[f"thr_{col}"].values
    return t, e, g, p["PatientID"].astype(str).values


def analyse(P, endpoint, lines, tables):
    cols = [c for c in NAMES if c in P.columns]
    point, draws = boot_c(P, cols)
    ref = "expert_clin"
    lines.append(f"\n--- {endpoint.upper()}: C-index, pooled out-of-fold, mean of 3 repeats, 95% bootstrap CI ---")
    for c in cols:
        lo, hi = np.nanpercentile(draws[c], [2.5, 97.5])
        s = f"{NAMES[c]:24s} {point[c]:.3f} (95% CI {lo:.3f}-{hi:.3f})"
        row = {"endpoint": endpoint, "model": NAMES[c], "C": point[c], "lo": lo, "hi": hi}
        if c != ref and c == "late_fusion_tuned":
            dd = draws[c] - draws[ref]
            dlo, dhi = np.nanpercentile(dd, [2.5, 97.5])
            pp = 2 * min(np.nanmean(dd <= 0), np.nanmean(dd >= 0))
            s += f"   vs clinical {point[c] - point[ref]:+.3f} (95% CI {dlo:+.3f} to {dhi:+.3f}; bootstrap p={max(pp, 1/len(dd)):.3f})"
            row.update(diff_vs_clin=point[c] - point[ref], diff_lo=dlo, diff_hi=dhi, p_boot=pp)
        lines.append(s); tables["ci"].append(row)

    lines.append(f"--- {endpoint.upper()}: high vs low risk (threshold = training-fold median) ---")
    for c in ("late_fusion_tuned", "expert_clin"):
        res = []
        for rep in sorted(P["repeat"].unique()):
            t, e, g, pid = risk_groups(P, c, rep)
            _, p_lr = logrank(t, e, g)
            hr, lo, hi, _ = cox_binary(t, e, g)
            res.append((p_lr, hr, lo, hi, g.sum(), (~g).sum()))
            if rep == 0:
                tables["km"].append(pd.DataFrame({"endpoint": endpoint, "model": NAMES[c], "PatientID": pid,
                                                  "time": t, "event": e, "high_risk": g.astype(int)}))
        p0, hr0, lo0, hi0, nh, nl = res[0]
        lines.append(f"{NAMES[c]:24s} repeat 0: HR {hr0:.2f} (95% CI {lo0:.2f}-{hi0:.2f}), log-rank p={p0:.2g}, "
                     f"n high/low {nh}/{nl};  log-rank p over repeats: " + ", ".join(f"{r[0]:.2g}" for r in res))

    lines.append(f"--- {endpoint.upper()}: time-dependent AUC (Uno IPCW), mean of 3 repeats ---")
    allp = P[P["repeat"] == 0]
    G = censor_surv(allp["time"].values.astype(float), allp["event"].values.astype(int))
    tmax = np.percentile(allp["time"], 85)
    grid = np.arange(0.5 * YEAR, tmax, 30.0)
    curves = {}
    for c in ("late_fusion_tuned", "expert_clin", "expert_pet"):
        if c not in P.columns:
            continue
        reps = per_repeat(P, c)
        curves[c] = np.array([np.nanmean([td_auc(t, e, r, x, G) for t, e, r, _, _ in reps]) for x in grid])
        s = f"{NAMES[c]:24s} " + "  ".join(
            f"{y} y: {np.nanmean([td_auc(t, e, r, y * YEAR, G) for t, e, r, _, _ in reps]):.3f}"
            for y in (1, 2, 3) if y * YEAR < tmax)
        lines.append(s)
        for y in (1, 2, 3):
            tables["auc"].append({"endpoint": endpoint, "model": NAMES[c], "years": y,
                                  "auc": np.nanmean([td_auc(t, e, r, y * YEAR, G) for t, e, r, _, _ in reps])})
    return grid, curves


# ---------------------------------------------------------------- figure
def km_panel(ax, t, e, g, title_ep):
    p_lr = logrank(t, e, g)[1]
    hr, lo, hi, _ = cox_binary(t, e, g)
    for grp, col, lab in ((False, BLUE, "Low risk"), (True, ORANGE, "High risk")):
        tt, ee = t[g == grp], e[g == grp]
        ts, S = km(tt, ee)
        x = np.r_[0, ts] / YEAR; y = np.r_[1, S]
        ax.step(x, y, where="post", color=col, lw=1.0, label=f"{lab} (n = {len(tt)})")
        cens = (ee == 0)
        if cens.any():
            idx = np.searchsorted(ts, tt[cens], side="right") - 1
            ax.plot(tt[cens] / YEAR, np.where(idx < 0, 1.0, S[np.clip(idx, 0, None)]), "|", color=col, ms=3, mew=0.5)
    xmax = np.ceil(np.percentile(t, 98) / YEAR)
    ax.set_xlim(0, xmax); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Time (years)"); ax.set_ylabel(f"{title_ep} probability")
    ptxt = "P < 0.001" if p_lr < 1e-3 else f"P = {p_lr:.3f}"
    ax.text(0.03, 0.05, f"HR {hr:.2f} (95% CI {lo:.2f}–{hi:.2f})\nLog-rank {ptxt}", transform=ax.transAxes,
            fontsize=6.5, va="bottom")
    ax.legend(loc="upper right", handlelength=1.5, bbox_to_anchor=(1.0, 1.06))
    # numbers at risk
    ticks = np.arange(0, xmax + 1e-9, 1 if xmax <= 6 else 2)
    ax.set_xticks(ticks)
    ax.text(-0.17, -0.21, "No. at risk", transform=ax.transAxes, fontsize=6, ha="left", va="top", color=GREY)
    for k, (grp, col) in enumerate(((False, BLUE), (True, ORANGE))):
        yy = -0.28 - 0.07 * k
        for x in ticks:
            ax.text(x / xmax, yy, str(int((t[g == grp] >= x * YEAR).sum())), transform=ax.transAxes,
                    fontsize=6, ha="center", va="top", color=col)
        ax.text(-0.17, yy, "Low" if not grp else "High", transform=ax.transAxes, fontsize=6, ha="left",
                va="top", color=col)


def auc_panel(ax, grid, curves):
    sty = {"late_fusion_tuned": (BLUE, "-", 1.2), "expert_clin": (BLACK, "--", 0.9), "expert_pet": (ORANGE, ":", 1.0)}
    for c, y in curves.items():
        col, ls, lw = sty[c]
        ax.plot(grid / YEAR, y, color=col, ls=ls, lw=lw, label=NAMES[c])
    ax.axhline(0.5, color=GREY, lw=0.5, ls=(0, (2, 2)))
    ax.set_ylim(0.4, 0.9); ax.set_xlim(grid[0] / YEAR, grid[-1] / YEAR)
    ax.set_xlabel("Time (years)"); ax.set_ylabel("Time-dependent AUC")
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.12), columnspacing=1.0, handlelength=2.0)
    ax.grid(axis="y", color="#e6e6e6", lw=0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data"))
    ap.add_argument("--fig", default=os.environ.get("UGMRF_FIGS", r"D:\Lung Cancer\paper\figures"))
    a = ap.parse_args()
    out = os.path.join(a.root, "runs", "clinical_utility")
    os.makedirs(out, exist_ok=True); os.makedirs(a.fig, exist_ok=True)
    style()
    lines = ["=== Clinical utility of the out-of-fold predictions (NSCLC-Radiogenomics, 5-fold x 3) ==="]
    tables = {"ci": [], "km": [], "auc": []}
    res = {}
    for ep in ("os", "rfs"):
        f = os.path.join(a.root, "runs", f"fusion2_{ep}", "predictions.csv")
        if not os.path.exists(f):
            print("missing", f, "- run PREDICTIONS.bat (it re-runs fusion_v2 first)"); return
        P = pd.read_csv(f, dtype={"PatientID": str})
        print(f"{ep}: {P['PatientID'].nunique()} patients, {len(P)} test predictions", flush=True)
        res[ep] = (P, *analyse(P, ep, lines, tables))
    pd.DataFrame(tables["ci"]).to_csv(os.path.join(out, "ci_table.csv"), index=False)
    pd.DataFrame(tables["auc"]).to_csv(os.path.join(out, "td_auc.csv"), index=False)
    pd.concat(tables["km"]).to_csv(os.path.join(out, "km_groups.csv"), index=False)
    txt = "\n".join(lines)
    open(os.path.join(out, "summary.txt"), "w", encoding="utf-8").write(txt)
    print(txt)

    fig, axs = plt.subplots(2, 2, figsize=(180 * MM, 150 * MM))
    fig.subplots_adjust(hspace=0.70, wspace=0.28, top=0.93)
    for k, (ep, lab) in enumerate((("os", "Overall survival"), ("rfs", "Recurrence-free survival"))):
        P, grid, curves = res[ep]
        t, e, g, _ = risk_groups(P, "late_fusion_tuned", 0)
        km_panel(axs[0, k], t, e, g, lab)
        panel(axs[0, k], "ab"[k], f"{lab}: risk groups from multimodal late fusion", below=-0.45)
        auc_panel(axs[1, k], grid, curves)
        panel(axs[1, k], "cd"[k], f"{lab}: time-dependent AUC", below=-0.22)
    fig.suptitle("Risk stratification and time-dependent discrimination of the multimodal model",
                 fontsize=9, fontweight="bold", y=0.985)
    save(fig, a.fig, "Fig4_clinical_utility")
    print("figure saved to", a.fig)


if __name__ == "__main__":
    main()
