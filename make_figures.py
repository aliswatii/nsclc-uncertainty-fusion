"""
Publication figures in Nature Communications style (Times New Roman).

  - widths: 180 mm (double column); text 7 pt, panel letters 8 pt bold lower-case
  - 0.5 pt axes, outward ticks, no top/right spines, no in-figure titles (titles go in the legend text)
  - outputs per figure: vector PDF (editable, embedded TrueType fonts), 600-dpi TIFF, PNG preview

    python make_figures.py                       # reads D:\\Lung Cancer\\data, writes D:\\Lung Cancer\\paper\\figures
    python make_figures.py --root <data> --out <dir>
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MM = 1 / 25.4
BLUE, ORANGE, BLACK, GREY, LIGHT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#9dc8f7", "#e6e6e6"


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "custom", "mathtext.rm": "serif",
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": BLACK,
        "axes.labelcolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK, "text.color": BLACK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "legend.frameon": False,
        "lines.linewidth": 1.0,
    })


def panel(ax, letter, title="", dx=None, dy=None, below=-0.22):
    """Sub-caption centred BELOW the panel: '(a) Panel title' (dx/dy kept for compatibility, unused)."""
    ax.text(0.5, below, f"({letter}) {title}".strip(), transform=ax.transAxes, fontsize=7.5,
            va="top", ha="center")


def save(fig, out, name):
    # no title inside the figure: the caption under the figure in the paper names it
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    for ext, kw in (("pdf", {}), ("tiff", {"pil_kwargs": {"compression": "tiff_lzw"}}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


def fig_robustness_and_experts(root, out):
    def cls(ix):
        return ix.str.split("_").str[1]
    ct = pd.read_csv(f"{root}/features/d1_ct_v2_icc.csv", index_col=0)["icc"]
    pet = pd.read_csv(f"{root}/features/d1_pet_v2_icc.csv", index_col=0)["icc"]
    fm = pd.read_csv(f"{root}/features/d1_fmcib_icc.csv", index_col=0)["icc"]
    classes = ["shape", "firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]
    names = ["Shape", "First-order", "GLCM", "GLRLM", "GLSZM", "GLDM", "NGTDM", "FMCIB (deep)"]
    f_ct = ct.groupby(cls(ct.index)).apply(lambda s: (s >= 0.75).mean()).reindex(classes) * 100
    f_pet = pet.groupby(cls(pet.index)).apply(lambda s: (s >= 0.75).mean()).reindex(classes) * 100
    fmv = (fm >= 0.75).mean() * 100

    fig, (a, b) = plt.subplots(1, 2, figsize=(180 * MM, 72 * MM), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.55})
    # a: robustness
    y = np.arange(len(names))[::-1].astype(float)
    d = 0.16
    a.scatter(f_ct.values, y[:-1] + d, s=14, color=BLUE, edgecolor="white", lw=0.6, zorder=3,
              label=f"CT radiomics ({len(ct)})")
    a.scatter(f_pet.values, y[:-1] - d, s=14, color=ORANGE, edgecolor="white", lw=0.6, zorder=3,
              label=f"PET radiomics ({len(pet)})")
    a.scatter([fmv], [y[-1]], s=14, marker="D", color=BLACK, edgecolor="white", lw=0.6, zorder=3,
              label=f"FMCIB foundation model ({len(fm)})")
    for v, yy in list(zip(f_ct.values, y[:-1] + d)) + list(zip(f_pet.values, y[:-1] - d)) + [(fmv, y[-1])]:
        a.text(v - 1.4, yy, f"{v:.0f}", fontsize=5.5, ha="right", va="center")
    a.set_yticks(y)
    a.set_yticklabels(names)
    a.set_xlim(48, 102)
    a.set_xlabel("Robust features (%; ICC ≥ 0.75)")
    a.xaxis.grid(True, color=GRID, lw=0.4)
    a.set_axisbelow(True)
    a.legend(loc="lower left", handletextpad=0.2, borderaxespad=0.1, title="Feature set (n features)",
             title_fontsize=6.5)
    panel(a, "a", "Feature robustness to outline, noise and resampling perturbation")

    # b: unimodal tuned experts, OS and RFS
    mods = [("expert_pet", "PET radiomics"), ("expert_clin", "Clinical"), ("expert_deep", "FMCIB (deep CT)"),
            ("expert_ct", "CT radiomics"), ("expert_gene", "RNA-seq")]
    os_ = pd.read_csv(f"{root}/runs/fusion2_os/fusion2_metrics.csv")
    rfs = pd.read_csv(f"{root}/runs/fusion2_rfs/fusion2_metrics.csv")
    y = np.arange(len(mods))[::-1].astype(float)
    for df, col, off, lab in ((os_, BLUE, d, "Overall survival"), (rfs, ORANGE, -d, "Recurrence-free survival")):
        m = np.array([df[c].mean() for c, _ in mods])
        s = np.array([df[c].std() for c, _ in mods])
        b.hlines(y + off, m - s, m + s, color=col, lw=0.8, alpha=0.45, zorder=2)
        b.scatter(m, y + off, s=14, color=col, edgecolor="white", lw=0.6, zorder=3, label=lab)
        for mm, yy in zip(m, y + off):
            b.text(0.895, yy, f"{mm:.3f}", fontsize=5.5, ha="right", va="center", color=BLACK)
    b.axvline(0.5, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)
    b.set_yticks(y)
    b.set_yticklabels([n for _, n in mods])
    b.set_xlim(0.40, 0.90)
    b.set_xlabel("C-index (mean ± s.d., 15 folds)")
    b.xaxis.grid(True, color=GRID, lw=0.4)
    b.set_axisbelow(True)
    b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.2,
             borderaxespad=0.2)
    panel(b, "b", "Prognostic performance of each modality alone")
    fig.suptitle("Robustness and prognostic value of CT, PET, foundation-model, transcriptomic and clinical features",
                 x=0.5, y=1.04, fontsize=8.5, fontweight="bold")
    save(fig, out, "Fig2_robustness_and_modalities")


def fig_fusion(root, out):
    rows = {}
    for ep in ("os", "rfs"):
        a_ = pd.read_csv(f"{root}/runs/fusion_{ep}/fusion_metrics.csv")
        b_ = pd.read_csv(f"{root}/runs/fusion2_{ep}/fusion2_metrics.csv")
        rows[ep] = [("Late fusion, tuned experts", b_["late_fusion_tuned"], True),
                    ("Reliability-weighted, tuned", b_["rel_weighted"], False),
                    ("Constrained stacking, tuned", b_["simplex_stack"], False),
                    ("Late fusion, fixed experts", a_["late_fusion"], False),
                    ("Unconstrained stacking", a_["stacking"], False),
                    ("Uncertainty-gated (UG-EF)", a_["UG-EF (ours)"], False),
                    ("Cross-attention transformer", a_["cross_attention"], False),
                    ("Early fusion (concatenation)", a_["early_concat"], False),
                    ("Tensor fusion", a_["tensor_fusion"], False),
                    ("Clinical Cox model", a_["cox_clin"], False)]
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 74 * MM), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, ep, letter, xlab in zip(axes, ("os", "rfs"), "ab",
                                    ("C-index, overall survival", "C-index, recurrence-free survival")):
        R = rows[ep]
        y = np.arange(len(R))[::-1]
        ax.axvline(R[-1][1].mean(), color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)
        for (name, s, best), yy in zip(R, y):
            m, sd = s.mean(), s.std()
            ax.hlines(yy, m - sd, m + sd, color=BLUE if best else LIGHT, lw=1.0, zorder=2)
            ax.scatter([m], [yy], s=20 if best else 13, color=BLUE, edgecolor="white", lw=0.6, zorder=3)
            ax.text(0.875, yy, f"{m:.3f}", fontsize=6, ha="right", va="center",
                    fontweight="bold" if best else "normal")
        ax.set_yticks(y)
        ax.set_yticklabels([n for n, _, _ in R])
        ax.set_xlim(0.50, 0.88)
        ax.set_xlabel(xlab + " (mean ± s.d., 15 folds)")
        ax.xaxis.grid(True, color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        panel(ax, letter, "Overall survival (63 events)" if letter == "a" else "Recurrence-free survival (88 events)",
              below=-0.20)
    fig.suptitle("Multimodal fusion strategies evaluated on identical cross-validation folds (NSCLC-Radiogenomics, n = 211)",
                 x=0.5, y=0.99, fontsize=8.5, fontweight="bold")
    save(fig, out, "Fig3_fusion_benchmark")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data"))
    ap.add_argument("--out", default=os.environ.get("UGMRF_FIGS", r"D:\Lung Cancer\paper\figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    from matplotlib import font_manager
    used = font_manager.findfont(font_manager.FontProperties(family="serif"))
    print("font used:", used)
    fig_robustness_and_experts(a.root, a.out)
    fig_fusion(a.root, a.out)
    print("saved to", a.out)


if __name__ == "__main__":
    main()
