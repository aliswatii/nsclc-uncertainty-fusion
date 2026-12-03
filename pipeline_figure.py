"""
Figure 1 - study overview (Nature Communications style, Times New Roman), drawn with matplotlib.

    python pipeline_figure.py [--out "D:\\Lung Cancer\\paper\\figures"]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from make_figures import BLACK, BLUE, GREY, MM, ORANGE, panel, save, style  # noqa: E402

FILL = {"blue": "#eaf2fc", "orange": "#fdeee5", "grey": "#f2f2f2", "white": "white"}
EDGE = {"blue": BLUE, "orange": ORANGE, "grey": "#8c8c8c", "white": BLACK}


def box(ax, x, y, w, h, title, body="", tone="grey", dashed=False, fs=6.3, title_fs=6.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=FILL[tone], ec=EDGE[tone], lw=0.7, ls=(0, (3, 2)) if dashed else "-"))
    if body:
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=title_fs, fontweight="bold")
        ax.text(x + w / 2, y + h - 1.6 - 3.6, body, ha="center", va="top", fontsize=fs, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold")


def arrow(ax, x0, y0, x1, y1, color=GREY, lw=0.8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def panel_a(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
    heads = [(1, 21, "Input (patients)"), (25, 33, "Feature extraction"), (61, 21, "Robustness filter"),
             (85, 14, "Features kept")]
    for x, w, t in heads:
        ax.text(x + w / 2, 58.5, t, ha="center", va="center", fontsize=6.8, color=GREY, style="italic")
    rows = [
        ("blue", "CT radiomics", "CT + expert tumour outline\n(n = 144)", "PyRadiomics",
         "11 extractions per tumour: ±15% outline,\nsub-voxel shift, noise, ±10% voxel size", "1,037 → 179"),
        ("blue", "Deep CT (FMCIB)", "50 mm CT cube at tumour\ncentre (n = 144)", "FMCIB foundation model (frozen)",
         "6 seed points per tumour,\n±4 mm jitter", "4,096 → 3,948"),
        ("orange", "PET radiomics", "FDG-PET (SUV) + corrected\noutline (n = 118)", "PyRadiomics",
         "11 extractions per tumour, same\nperturbations in native PET space", "851 → 132"),
        ("grey", "Transcriptome", "Tumour RNA-seq\n(n = 130)", "Expression matrix",
         "log2(FPKM + 1); genes expressed\nin ≥ 50% of tumours", "13,035 genes"),
        ("grey", "Clinical", "Clinical record\n(n = 211)", "Clinical variables",
         "age, sex, T stage, N stage,\nhistology, smoking", "6 variables"),
    ]
    h, gap, top = 9.6, 1.4, 56.2
    for k, (tone, name, src, ptitle, pbody, kept) in enumerate(rows):
        y = top - (k + 1) * h - k * gap
        box(ax, 1, y, 21, h, name, src, tone)
        box(ax, 25, y, 33, h, ptitle, pbody, "white", fs=6.2, title_fs=6.5)
        filt = "ICC(1,1) ≥ 0.75\nremove |r| > 0.9" if k < 3 else ("top-variance genes\n(in-fold)" if k == 3
                                                                    else "z-scored,\nmean-imputed")
        box(ax, 61, y, 21, h, filt, "", "white", title_fs=6.3)
        ax.text(85 + 7, y + h / 2, kept, ha="center", va="center", fontsize=7, fontweight="bold",
                color=EDGE[tone] if tone != "grey" else BLACK)
        for x0, x1 in ((22, 25), (58, 61), (82, 85)):
            arrow(ax, x0, y + h / 2, x1, y + h / 2)
    # make the robustness-filter titles regular weight (they are short descriptions, not headings)
    for t in ax.texts:
        if t.get_text().startswith(("ICC", "top-variance", "z-scored")):
            t.set_fontweight("normal"); t.set_fontsize(6.2)


def panel_b(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
    # outer CV frame
    ax.add_patch(FancyBboxPatch((1, 4), 64, 38, boxstyle="round,pad=0,rounding_size=1.5", fc="none",
                                ec=GREY, lw=0.6, ls=(0, (4, 2))))
    ax.text(3, 40.4, "Outer 5-fold cross-validation × 3 repeats (identical folds for every method)",
            fontsize=6.3, color=GREY, style="italic", va="top")
    mods = [("CT", "blue"), ("FMCIB", "blue"), ("PET", "orange"), ("RNA", "grey"), ("Clinical", "grey")]
    for k, (m, tone) in enumerate(mods):
        y = 31.5 - k * 6.2
        box(ax, 4, y, 13, 4.8, m, "", tone, title_fs=6.4)
        arrow(ax, 17, y + 2.4, 21, y + 2.4)
    box(ax, 21, 7.5, 18, 28.8, "Per-modality expert",
        "in-fold univariable\nfeature ranking\n\nridge Cox model\n\nk and λ tuned by\ninner 5-fold CV\n\n"
        "risk z-scored with\ntraining statistics", "white", fs=6.2)
    arrow(ax, 39, 21.9, 43, 21.9)
    box(ax, 43, 14, 19.5, 15.8, "Late fusion",
        "equal-weight mean of\nz-scored expert risks\n\nmissing modality is\nskipped, not imputed", "blue", fs=6.2)
    ax.text(31.8, 5.3, "→ every patient is used, whatever modalities are available",
            fontsize=6.0, color=GREY, ha="center")
    arrow(ax, 62.5, 27, 69, 27, color=BLACK)
    box(ax, 69, 24.5, 30, 17.5, "Evaluation",
        "C-index (95% bootstrap CI)\nhigh- vs low-risk Kaplan–Meier\ntime-dependent AUC (1–3 years)\n"
        "overall and recurrence-free survival", "white", fs=6.2)
    box(ax, 69, 4, 30, 17.5, "Compared fusion strategies",
        "early concatenation, stacking,\nsimplex stacking, reliability weighting,\ncross-attention transformer,\n"
        "tensor fusion, evidential (UG-EF)", "grey", fs=6.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("UGMRF_FIGS", r"D:\Lung Cancer\paper\figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    fig = plt.figure(figsize=(180 * MM, 175 * MM))
    axa = fig.add_axes([0.0, 0.47, 1.0, 0.45])
    axb = fig.add_axes([0.0, 0.09, 1.0, 0.33])
    panel_a(axa); panel_b(axb)
    panel(axa, "a", "Robust feature extraction from five data sources (NSCLC-Radiogenomics, n = 211)", below=0.0)
    panel(axb, "b", "Tuned per-modality experts, late fusion and evaluation", below=0.03)
    fig.suptitle("Study overview: robustness-aware multimodal survival modelling in non-small cell lung cancer",
                 fontsize=9, fontweight="bold", y=0.975)
    save(fig, a.out, "Fig1_study_overview")
    print("saved", os.path.join(a.out, "Fig1_study_overview.pdf"))


if __name__ == "__main__":
    main()
