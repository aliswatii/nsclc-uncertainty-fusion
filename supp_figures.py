"""
Supplementary figures (same Nature Communications style as the main figures).

  S1  Feature-selection frequency: which features the tuned experts used in each of the 15 outer folds
      (recomputed exactly: same folds and in-fold ranking as fusion_v2.py; k per fold read from fusion2_choices.csv)
  S2  What the robust features capture: Spearman correlation of the most-selected imaging features with each
      other and with clinical variables (a), and their univariable C-index for overall survival (b)
  S3  Calibration of the fused risk score: out-of-fold risks recalibrated to survival probabilities by an inner
      5-fold Cox/Breslow fit, predicted vs Kaplan-Meier observed survival by quintile at 2 and 3 years

    python supp_figures.py [--root "D:\\Lung Cancer\\data"] [--fig "D:\\Lung Cancer\\paper\\figures"]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import train  # noqa: E402
from eval_metrics import c_index  # noqa: E402
from make_figures import BLACK, BLUE, GREY, MM, ORANGE, panel, save, style  # noqa: E402

AQUA, YELLOW, RED, MID = "#00b894", "#f2a600", "#ec4647", "#efefef"
MODS = [("ct", "CT radiomics", BLUE), ("pet", "PET radiomics", ORANGE),
        ("deep", "FMCIB deep CT", AQUA), ("gene", "RNA-seq", YELLOW)]
CLIN = ["age", "male", "t_stage", "n_stage", "adeno", "smoker"]
CLIN_LABEL = {"age": "Age", "male": "Male sex", "t_stage": "T stage", "n_stage": "N stage",
              "adeno": "Adenocarcinoma", "smoker": "Smoker"}
YEAR = 365.25


def pretty(name, mod):
    if mod == "gene":
        return str(name)
    if mod == "deep":
        s = str(name)
        return "FMCIB " + s.split("_")[-1] if "_" in s else "FMCIB " + s
    s = str(name)
    for a, b in (("log-sigma-1-0-mm-3D_", "LoG1 "), ("log-sigma-3-0-mm-3D_", "LoG3 "), ("original_", ""),
                 ("wavelet-", "W-")):
        s = s.replace(a, b)
    s = s.replace("_", " ")
    return s if len(s) <= 34 else s[:33] + "…"


def endpoint_data(d, ep):
    d = {k: v.copy() for k, v in d.items()}
    if ep == "rfs":
        d["clin"]["time_days"], d["clin"]["event"] = d["clin"]["rfs_time"], d["clin"]["rfs_event"]
        d["clin"] = d["clin"][d["clin"]["time_days"] > 0]
    return d


def selections(d, ep, choices, folds=5, repeats=3):
    """Re-create every outer fold's in-fold ranking and keep the top-k the tuned expert used."""
    d = endpoint_data(d, ep)
    ids = np.array(d["clin"].index)
    ev = d["clin"]["event"].values
    rec = []
    for r in range(repeats):
        for f, (i, _) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=r).split(ids, ev)):
            prep = train.Prep(1000, 20, 50).fit(d, list(ids[i]))
            row = choices[(choices["repeat"] == r) & (choices["fold"] == f)]
            if row.empty:
                continue
            row = row.iloc[0]
            for m, _, _ in MODS:
                k = row.get(f"k_{m}", np.nan)
                if pd.isna(k):
                    continue
                names = prep.genes if m == "gene" else prep.cols.get(m, [])
                for n in list(names)[: int(k)]:
                    rec.append((ep, r * folds + f, m, n))
    return pd.DataFrame(rec, columns=["endpoint", "fold", "mod", "feature"])


# ------------------------------------------------------------------ S1
def fig_s1(sel, out, top=8):
    freq = sel.groupby(["mod", "feature"]).size().rename("n").reset_index()
    rows = []
    for m, lab, col in MODS:
        f = freq[freq["mod"] == m].sort_values("n", ascending=False).head(top)
        rows += [(m, n) for n in f["feature"]]
    if not rows:
        print("S1: nothing to plot"); return [], freq
    eps = [e for e in ("os", "rfs") if e in set(sel["endpoint"])]
    nf = {e: sel.loc[sel["endpoint"] == e, "fold"].nunique() for e in eps}
    H = len(rows) * 3.4 + 42
    fig = plt.figure(figsize=(180 * MM, H * MM))
    gs = fig.add_gridspec(1, len(eps) + 1, width_ratios=[1] * len(eps) + [0.32], wspace=0.06,
                          left=0.33, right=0.97, top=1 - 14 / (len(rows) * 3.4 + 42),
                          bottom=24 / (len(rows) * 3.4 + 42))
    cmap = ListedColormap(["#f4f4f4"] + [c for _, _, c in MODS])
    mid = {m: i + 1 for i, (m, _, _) in enumerate(MODS)}
    for k, e in enumerate(eps):
        ax = fig.add_subplot(gs[0, k])
        M = np.zeros((len(rows), nf[e]))
        s = sel[sel["endpoint"] == e]
        for y, (m, n) in enumerate(rows):
            for fo in s[(s["mod"] == m) & (s["feature"] == n)]["fold"]:
                M[y, int(fo)] = mid[m]
        ax.imshow(M, cmap=cmap, vmin=0, vmax=len(MODS), aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(nf[e]) - 0.5, minor=True); ax.set_yticks(np.arange(len(rows)) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
        ax.set_xticks(range(0, nf[e], 5)); ax.set_xticklabels([str(i + 1) for i in range(0, nf[e], 5)])
        ax.set_xlabel("Outer test fold")
        for sp in ax.spines.values():
            sp.set_visible(False)
        if k == 0:
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([pretty(n, m) for m, n in rows], fontsize=6)
            for t, (m, _) in zip(ax.get_yticklabels(), rows):
                t.set_color(BLACK)
        else:
            ax.set_yticks([])
        axes_h = H * (1 - 14 / H - 24 / H)
        panel(ax, "ab"[k], "Overall survival" if e == "os" else "Recurrence-free survival",
              below=-13 / axes_h)
    # frequency bars, coloured by modality, labelled with the count
    axb = fig.add_subplot(gs[0, -1])
    tot = sum(nf.values())
    vals = [int(freq[(freq["mod"] == m) & (freq["feature"] == n)]["n"].iloc[0]) for m, n in rows]
    axb.barh(range(len(rows)), [v / tot * 100 for v in vals], color=[dict((a, c) for a, _, c in MODS)[m]
                                                                     for m, _ in rows], height=0.7)
    for y, v in enumerate(vals):
        axb.text(v / tot * 100 + 2, y, f"{v}/{tot}", va="center", fontsize=5.5, color=BLACK)
    axb.set_ylim(len(rows) - 0.5, -0.5); axb.set_xlim(0, 130); axb.set_yticks([])
    axb.set_xticks([0, 50, 100]); axb.set_xlabel("Folds (%)")
    axb.spines["left"].set_visible(False)
    # modality legend above
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in MODS]
    fig.legend(handles, [lab for _, lab, _ in MODS], loc="upper center", ncol=4,
               bbox_to_anchor=(0.62, 1 - 4 / (len(rows) * 3.4 + 42)), handlelength=1.0, columnspacing=1.6)
    fig.suptitle("Features selected by the tuned modality experts in each cross-validation fold",
                 fontsize=9, fontweight="bold", y=0.995)
    save(fig, out, "FigS1_feature_selection")
    return rows, freq


# ------------------------------------------------------------------ S2
def fig_s2(d, freq, out, top=5):
    cols, labels, groups = [], [], []
    X = pd.DataFrame(index=d["clin"].index)
    for m, lab, col in MODS[:3]:
        key = f"{m}_mu"
        if key not in d:
            continue
        f = freq[freq["mod"] == m].sort_values("n", ascending=False).head(top)
        for n in f["feature"]:
            if n in d[key].columns:
                c = f"{m}:{n}"
                X[c] = d[key][n].reindex(X.index)
                cols.append(c); labels.append(pretty(n, m)); groups.append(m)
    for v in CLIN:
        if v in d["clin"]:
            X[f"clin:{v}"] = d["clin"][v]
            cols.append(f"clin:{v}"); labels.append(CLIN_LABEL[v]); groups.append("clin")
    R = X[cols].corr(method="spearman", min_periods=20).values
    t, e = d["clin"]["time_days"].values, d["clin"]["event"].values.astype(int)
    cidx = []
    for c in cols:
        x = X[c].values
        ok = ~np.isnan(x)
        cidx.append(c_index(t[ok], e[ok], x[ok]) if ok.sum() > 20 else np.nan)

    n = len(cols)
    fig = plt.figure(figsize=(180 * MM, 128 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.03, 0.42], wspace=0.22, left=0.21, right=0.97,
                          top=0.88, bottom=0.2)
    ax = fig.add_subplot(gs[0, 0])
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, MID, RED])
    im = ax.imshow(np.where(np.isnan(R), 0, R), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=5.5); ax.set_yticklabels(labels, fontsize=5.5)
    ax.set_xticks(np.arange(n) - 0.5, minor=True); ax.set_yticks(np.arange(n) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=0.8); ax.tick_params(which="minor", length=0)
    ax.tick_params(axis="y", which="major", pad=9, length=0); ax.tick_params(axis="x", which="major", pad=9, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    gcol = {m: c for m, _, c in MODS}; gcol["clin"] = GREY
    bounds = [i for i in range(1, n) if groups[i] != groups[i - 1]]
    for b in bounds:
        ax.axhline(b - 0.5, color=BLACK, lw=0.7); ax.axvline(b - 0.5, color=BLACK, lw=0.7)
    for i, g in enumerate(groups):  # modality colour ticks beside the labels
        ax.add_patch(plt.Rectangle((-1.15, i - 0.45), 0.55, 0.9, color=gcol[g], clip_on=False))
        ax.add_patch(plt.Rectangle((i - 0.45, n - 0.4 + 0.15), 0.9, 0.55, color=gcol[g], clip_on=False))
    cax = fig.add_subplot(gs[0, 1])
    cb = fig.colorbar(im, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1]); cb.set_label("Spearman correlation")
    cb.outline.set_linewidth(0.4)
    cb.ax.yaxis.set_label_position("left")
    panel(ax, "a", "Correlation between robust features and clinical variables", below=-0.6)

    axc = fig.add_subplot(gs[0, 2])
    yy = np.arange(n)
    axc.axvline(0.5, color=GREY, lw=0.6, ls=(0, (2, 2)))
    for i in range(n):
        if np.isnan(cidx[i]):
            continue
        axc.plot([0.5, cidx[i]], [i, i], color=gcol[groups[i]], lw=1.2)
        axc.scatter([cidx[i]], [i], s=14, color=gcol[groups[i]], edgecolor="white", lw=0.5, zorder=3)
    axc.set_ylim(n - 0.5, -0.5); axc.set_yticks(yy); axc.set_yticklabels([])
    axc.set_xlim(0.25, 0.75); axc.set_xlabel("Univariable C-index (OS)")
    axc.grid(axis="x", color="#e6e6e6", lw=0.4)
    panel(axc, "b", "Association with survival", below=-0.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=gcol[g]) for g in ("ct", "pet", "deep", "clin")]
    fig.legend(handles, ["CT radiomics", "PET radiomics", "FMCIB deep CT", "Clinical"], loc="upper center",
               ncol=4, bbox_to_anchor=(0.58, 0.955), handlelength=1.0, columnspacing=1.6)
    fig.suptitle("What the most-selected robust features capture", fontsize=9, fontweight="bold", y=0.995)
    save(fig, out, "FigS2_feature_correlation")
    return pd.DataFrame({"feature": labels, "group": groups, "c_index_os": cidx})


# ------------------------------------------------------------------ S3
def cox1d(t, e, x):
    o = np.argsort(-t); t, e, x = t[o], e[o], x[o]
    b = 0.0
    for _ in range(60):
        w = np.exp(b * x); cs = np.cumsum(w); m = np.cumsum(w * x) / cs
        g = np.sum(e * (x - m)); h = np.sum(e * (np.cumsum(w * x * x) / cs - m ** 2))
        if h <= 0:
            break
        st = g / h; b += st
        if abs(st) < 1e-9:
            break
    return b


def breslow(t, e, x, b):
    ts = np.unique(t[e == 1])
    w = np.exp(b * x)
    H = np.cumsum([((t == s) & (e == 1)).sum() / w[t >= s].sum() for s in ts])
    return ts, H


def km_at(t, e, tau):
    s, var = 1.0, 0.0
    for x in np.unique(t[(e == 1) & (t <= tau)]):
        n = (t >= x).sum(); d = ((t == x) & (e == 1)).sum()
        s *= 1 - d / n
        if n > d:
            var += d / (n * (n - d))
    se = s * np.sqrt(var)
    return s, max(0.0, s - 1.96 * se), min(1.0, s + 1.96 * se)


def recalibrated(P, col="late_fusion_tuned", repeat=0, seed=0):
    p = P[(P["repeat"] == repeat) & P[col].notna()].reset_index(drop=True)
    t, e, x = p["time"].values.astype(float), p["event"].values.astype(int), p[col].values.astype(float)
    pred = {}
    for a, b_ in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, e):
        beta = cox1d(t[a], e[a], x[a])
        ts, H = breslow(t[a], e[a], x[a], beta)
        for tau in (2, 3):
            i = np.searchsorted(ts, tau * YEAR, side="right") - 1
            H0 = H[i] if i >= 0 else 0.0
            pred.setdefault(tau, np.zeros(len(x)))[b_] = np.exp(-H0 * np.exp(beta * x[b_]))
    return t, e, pred


def fig_s3(root, out):
    res, lines = {}, []
    for ep in ("os", "rfs"):
        f = os.path.join(root, "runs", f"fusion2_{ep}", "predictions.csv")
        if os.path.exists(f):
            res[ep] = recalibrated(pd.read_csv(f, dtype={"PatientID": str}))
    if not res:
        print("S3: predictions.csv missing - run PREDICTIONS.bat first"); return []
    fig, axs = plt.subplots(1, 4, figsize=(180 * MM, 62 * MM))
    fig.subplots_adjust(wspace=0.42, top=0.80, bottom=0.30, left=0.07, right=0.985)
    k = 0
    for ep, lab in (("os", "Overall survival"), ("rfs", "Recurrence-free survival")):
        if ep not in res:
            continue
        t, e, pred = res[ep]
        for tau in (2, 3):
            ax = axs[k]
            p = pred[tau]
            q = pd.qcut(p, 5, labels=False, duplicates="drop")
            mp, ob, lo, hi = [], [], [], []
            for g in sorted(np.unique(q)):
                m = q == g
                s, l_, h_ = km_at(t[m], e[m], tau * YEAR)
                mp.append(p[m].mean()); ob.append(s); lo.append(l_); hi.append(h_)
            mp, ob = np.array(mp), np.array(ob)
            ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls=(0, (3, 2)))
            ax.vlines(mp, lo, hi, color=BLUE, lw=0.9, alpha=0.6)
            ax.plot(mp, ob, color=BLUE, lw=0.9)
            ax.scatter(mp, ob, s=16, color=BLUE, edgecolor="white", lw=0.6, zorder=3)
            err = np.mean(np.abs(mp - ob))
            ax.text(0.04, 0.96, f"Mean |error| {err:.3f}", transform=ax.transAxes, va="top", fontsize=6)
            lo_ax = max(0.0, min(min(mp), min(lo)) - 0.08)
            ax.set_xlim(lo_ax, 1.0); ax.set_ylim(lo_ax, 1.0); ax.set_aspect("equal")
            ax.set_xlabel(f"Predicted {tau}-year survival"); ax.set_ylabel(f"Observed {tau}-year survival")
            panel(ax, "abcd"[k], f"{lab}, {tau} years", below=-0.38)
            lines.append(f"{ep.upper()} {tau} y: mean |predicted - observed| over quintiles = {err:.3f}; "
                         f"predicted {np.round(mp, 3).tolist()} observed {np.round(ob, 3).tolist()}")
            k += 1
    for j in range(k, 4):
        axs[j].axis("off")
    fig.suptitle("Calibration of the fused risk score (quintiles of predicted survival, Kaplan-Meier observed)",
                 fontsize=9, fontweight="bold", y=0.99)
    save(fig, out, "FigS3_calibration")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data"))
    ap.add_argument("--fig", default=os.environ.get("UGMRF_FIGS", r"D:\Lung Cancer\paper\figures"))
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    out = os.path.join(a.root, "runs", "supplementary"); os.makedirs(out, exist_ok=True)
    style()
    train.CLIN[:] = CLIN
    d = train.load(os.path.join(a.root, "cohorts", "D1"))
    sels = []
    for ep in ("os", "rfs"):
        f = os.path.join(a.root, "runs", f"fusion2_{ep}", "fusion2_choices.csv")
        if os.path.exists(f):
            print(f"S1: re-creating the {ep.upper()} folds ...", flush=True)
            sels.append(selections(d, ep, pd.read_csv(f)))
    sel = pd.concat(sels) if sels else pd.DataFrame(columns=["endpoint", "fold", "mod", "feature"])
    sel.to_csv(os.path.join(out, "selected_features_per_fold.csv"), index=False)
    _, freq = fig_s1(sel, a.fig)
    freq.sort_values(["mod", "n"], ascending=[True, False]).to_csv(os.path.join(out, "selection_frequency.csv"),
                                                                   index=False)
    print("S2: correlations ...", flush=True)
    cs = fig_s2(d, freq, a.fig)
    cs.to_csv(os.path.join(out, "feature_c_index.csv"), index=False)
    print("S3: calibration ...", flush=True)
    lines = fig_s3(a.root, a.fig)
    txt = "\n".join(["=== Supplementary analyses ===", "Most-selected features (folds out of OS+RFS):"] +
                    [f"  {r['mod']:5s} {r['n']:3d}  {r['feature']}" for _, r in
                     freq.sort_values("n", ascending=False).groupby("mod").head(5).iterrows()] +
                    ["Calibration:"] + ["  " + s for s in lines])
    open(os.path.join(out, "summary.txt"), "w", encoding="utf-8").write(txt)
    print(txt)
    print("figures saved to", a.fig)


if __name__ == "__main__":
    main()
