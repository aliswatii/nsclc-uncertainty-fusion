"""
Figure 5 - representative patients (real CT / PET images), Nature Communications style.

Rows: two low-risk and two high-risk patients (out-of-fold fused risk, overall survival, first repetition),
chosen automatically among patients with both CT and PET: lowest-risk patients still alive after >= 3 years and
highest-risk patients who died within 3 years.
Columns:
  (a) CT axial slice through the largest tumour cross-section, lung window, expert tumour outline
  (b) zoomed CT: original outline (solid) and four perturbed outlines used in robustness testing (85-115 % volume,
      sub-voxel shift) - what the ICC filter is tested against
  (c) FDG-PET (SUV) through the PET tumour, with the PET outline
  (d) contribution of each modality expert (z-scored risk) and the fused risk

    python fig5_representative.py [--root "D:\\Lung Cancer\\data"] [--fig "D:\\Lung Cancer\\paper\\figures"]
                                  [--patients R01-001 R01-002 R01-003 R01-004]   (optional: choose patients)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402

from make_figures import BLACK, BLUE, GREY, MM, ORANGE, panel, save, style  # noqa: E402

AQUA, YELLOW = "#00b894", "#f2a600"
YEAR = 365.25
EXPERTS = [("expert_clin", "Clinical", GREY), ("expert_ct", "CT radiomics", BLUE),
           ("expert_deep", "FMCIB deep CT", AQUA), ("expert_pet", "PET radiomics", ORANGE),
           ("expert_gene", "RNA-seq", YELLOW)]


def read_image(path):
    """-> (array z,y,x as float, spacing x,y,z in mm). SimpleITK is only needed here."""
    import SimpleITK as sitk
    im = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(im).astype(np.float32), np.array(im.GetSpacing(), float)


def load(folder, img, msk):
    pi, pm = os.path.join(folder, img), os.path.join(folder, msk)
    if not (os.path.exists(pi) and os.path.exists(pm)):
        return None
    a, sp = read_image(pi)
    m, _ = read_image(pm)
    m = m > 0
    if m.shape != a.shape or not m.any():
        return None
    return a, m, sp


def best_slice(m):
    return int(np.argmax(m.reshape(m.shape[0], -1).sum(1)))


def perturbed_masks(m, sp, rng, factors=(0.85, 0.92, 1.08, 1.15)):
    """Grow/shrink the 3D outline to factor x volume via a signed distance map, then shift by <= 0.5 voxel."""
    zyx = (sp[2], sp[1], sp[0])
    inside = ndimage.distance_transform_edt(m, sampling=zyx)
    outside = ndimage.distance_transform_edt(~m, sampling=zyx)
    sd = np.where(m, -inside, outside)
    v = int(m.sum())
    out = []
    for f in factors:
        k = int(np.clip(round(f * v), 27, sd.size - 1))
        thr = np.partition(sd.ravel(), k - 1)[k - 1]
        pm = sd <= thr
        shift = rng.uniform(-0.5, 0.5, 3)
        pm = ndimage.shift(pm.astype(np.float32), shift, order=1) > 0.5
        out.append(pm)
    return out


def crop_box(m2, sp_xy, half_mm):
    yy, xx = np.nonzero(m2)
    cy, cx = yy.mean(), xx.mean()
    hy, hx = half_mm / sp_xy[1], half_mm / sp_xy[0]
    return (int(max(0, cy - hy)), int(min(m2.shape[0], cy + hy)), int(max(0, cx - hx)), int(min(m2.shape[1], cx + hx)))


def scalebar(ax, sp_x, mm=10, color="white"):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    L = mm / sp_x
    xs = x0 + 0.06 * (x1 - x0); ys = y0 + 0.08 * (y1 - y0) if y0 < y1 else y0 - 0.08 * (y0 - y1)
    ax.plot([xs, xs + L], [ys, ys], color=color, lw=1.5, solid_capstyle="butt")
    halo = [pe.withStroke(linewidth=1.6, foreground="black" if color == "white" else "white")]
    ax.lines[-1].set_path_effects(halo)
    ax.text(xs + L / 2, ys - 0.03 * abs(y1 - y0) * (1 if y0 > y1 else -1), f"{mm} mm", color=color,
            ha="center", va="bottom" if y0 > y1 else "top", fontsize=5.5, path_effects=halo)


def pick_patients(P, nifti, n=2):
    p = P[P["repeat"] == 0].copy()
    p = p[p["expert_ct"].notna() & p["expert_pet"].notna()] if "expert_pet" in p else p[p["expert_ct"].notna()]
    ok = [pid for pid in p["PatientID"] if os.path.exists(os.path.join(nifti, pid, "ct.nii.gz"))
          and os.path.exists(os.path.join(nifti, pid, "pet_suv.nii.gz"))]
    p = p[p["PatientID"].isin(ok)]
    low = p[(p["event"] == 0) & (p["time"] >= 3 * YEAR)].sort_values("late_fusion_tuned").head(n)
    high = p[(p["event"] == 1) & (p["time"] <= 3 * YEAR)].sort_values("late_fusion_tuned", ascending=False).head(n)
    if len(low) < n:
        low = p.sort_values("late_fusion_tuned").head(n)
    if len(high) < n:
        high = p.sort_values("late_fusion_tuned", ascending=False).head(n)
    return pd.concat([low, high])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data"))
    ap.add_argument("--fig", default=os.environ.get("UGMRF_FIGS", r"D:\Lung Cancer\paper\figures"))
    ap.add_argument("--patients", nargs="*")
    a = ap.parse_args()
    style()
    nifti = os.path.join(a.root, "nifti", "nsclc_radiogenomics")
    P = pd.read_csv(os.path.join(a.root, "runs", "fusion2_os", "predictions.csv"), dtype={"PatientID": str})
    if a.patients:
        rows = P[(P["repeat"] == 0) & P["PatientID"].isin(a.patients)].set_index("PatientID").loc[a.patients]
        rows = rows.reset_index()
    else:
        rows = pick_patients(P, nifti)
    print("patients:", list(rows["PatientID"]), flush=True)
    rng = np.random.default_rng(7)
    nrow = len(rows)
    H = nrow * 40 + 30
    fig = plt.figure(figsize=(180 * MM, H * MM))
    gs = fig.add_gridspec(nrow, 4, width_ratios=[1, 1, 1, 1.15], wspace=0.06, hspace=0.12,
                          left=0.085, right=0.985, top=1 - 13 / H, bottom=20 / H)
    lines = []
    for r, (_, row) in enumerate(rows.iterrows()):
        pid = row["PatientID"]
        high = row["late_fusion_tuned"] > row["thr_late_fusion_tuned"]
        gcol = ORANGE if high else BLUE
        ct = load(os.path.join(nifti, pid), "ct.nii.gz", "gtv.nii.gz")
        pet = load(os.path.join(nifti, pid), "pet_suv.nii.gz", "pet_gtv.nii.gz")
        axs = [fig.add_subplot(gs[r, c]) for c in range(4)]
        for ax in axs[:3]:
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        # (a) whole CT slice
        if ct is not None:
            img, m, sp = ct
            z = best_slice(m)
            sl, ms = img[z], m[z]
            axs[0].imshow(sl, cmap="gray", vmin=-1350, vmax=150, interpolation="bilinear")
            axs[0].contour(ms, levels=[0.5], colors=[YELLOW], linewidths=0.8)
            body = sl > -500
            if body.any():
                yy, xx = np.nonzero(ndimage.binary_opening(body, iterations=3) if body.sum() > 100 else body)
                axs[0].set_xlim(xx.min() - 5, xx.max() + 5); axs[0].set_ylim(yy.max() + 5, yy.min() - 5)
            # (b) zoom with perturbed outlines
            diam = 2 * np.sqrt(ms.sum() * sp[0] * sp[1] / np.pi)
            y0, y1, x0, x1 = crop_box(ms, sp, max(25.0, 1.3 * diam))
            axs[1].imshow(sl[y0:y1, x0:x1], cmap="gray", vmin=-1350, vmax=150, interpolation="bilinear")
            for pm in perturbed_masks(m, sp, rng):
                axs[1].contour(pm[z][y0:y1, x0:x1], levels=[0.5], colors=[AQUA], linewidths=0.5, alpha=0.9)
            axs[1].contour(ms[y0:y1, x0:x1], levels=[0.5], colors=[YELLOW], linewidths=1.0)
            scalebar(axs[1], sp[0])
            vol = m.sum() * np.prod(sp) / 1000
        else:
            vol = np.nan
            for ax in axs[:2]:
                ax.text(0.5, 0.5, "No CT", ha="center", va="center", transform=ax.transAxes, color=GREY)
        # (c) PET
        if pet is not None:
            img, m, sp = pet
            z = best_slice(m)
            sl, ms = img[z], m[z]
            y0, y1, x0, x1 = crop_box(ms, sp, 90.0)
            vmax = max(5.0, float(np.percentile(img[m], 95)))
            axs[2].imshow(sl[y0:y1, x0:x1], cmap="gray_r", vmin=0, vmax=vmax, interpolation="bilinear")
            axs[2].contour(ms[y0:y1, x0:x1], levels=[0.5], colors=[ORANGE], linewidths=0.9)
            axs[2].text(0.04, 0.95, f"SUVmax {img[m].max():.1f}", transform=axs[2].transAxes, va="top",
                        fontsize=5.5, color=BLACK)
            scalebar(axs[2], sp[0], mm=20, color=BLACK)
        else:
            axs[2].text(0.5, 0.5, "No PET", ha="center", va="center", transform=axs[2].transAxes, color=GREY)
        # (d) expert contributions
        ax = axs[3]
        names, vals, cols = [], [], []
        for c, lab, col in EXPERTS:
            if c in row and pd.notna(row[c]):
                names.append(lab); vals.append(float(row[c])); cols.append(col)
        names.append("Fused risk"); vals.append(float(row["late_fusion_tuned"])); cols.append(BLACK)
        y = np.arange(len(names))
        ax.barh(y, vals, color=cols, height=0.62)
        ax.axvline(0, color=BLACK, lw=0.5)
        ax.axvline(row["thr_late_fusion_tuned"], color=GREY, lw=0.6, ls=(0, (2, 2)))
        lim = max(2.0, np.nanmax(np.abs(vals)) * 1.15)
        ax.set_xlim(-lim, lim); ax.set_ylim(len(names) - 0.5, -0.6)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=5.8); ax.tick_params(axis="y", length=0)
        ax.yaxis.tick_right()
        ax.spines["left"].set_visible(False); ax.spines["right"].set_visible(False)
        if r == nrow - 1:
            ax.set_xlabel("Risk (z-score)")
        else:
            ax.set_xticklabels([])
        # row label
        yrs = row["time"] / YEAR
        outcome = f"died at {yrs:.1f} y" if row["event"] == 1 else f"alive at {yrs:.1f} y"
        axs[0].text(-0.08, 0.5, f"{'High' if high else 'Low'} risk\n{pid}\n{outcome}", transform=axs[0].transAxes,
                    rotation=90, ha="right", va="center", fontsize=6.3, color=BLACK)
        axs[0].add_patch(plt.Rectangle((-0.045, 0.0), 0.025, 1.0, transform=axs[0].transAxes, color=gcol,
                                       clip_on=False))
        lines.append(f"{pid}: {'high' if high else 'low'} risk, fused {row['late_fusion_tuned']:+.2f}, {outcome}, "
                     f"CT tumour volume {vol:.1f} ml")
    for k, t in enumerate(["CT with expert outline", "Perturbed outlines",
                           "FDG-PET (SUV)", "Modality contributions"]):
        bb = gs[nrow - 1, k].get_position(fig)
        fig.text((bb.x0 + bb.x1) / 2, (20 / H) * 0.12, f"({'abcd'[k]}) {t}", ha="center", va="bottom", fontsize=7.5)
    fig.suptitle("Representative low- and high-risk patients: imaging, robustness perturbations and fused risk",
                 fontsize=9, fontweight="bold", y=0.997)
    save(fig, a.fig, "Fig5_representative_patients")
    out = os.path.join(a.root, "runs", "supplementary"); os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "fig5_patients.txt"), "w").write("\n".join(lines))
    print("\n".join(lines)); print("saved Fig5_representative_patients to", a.fig)


if __name__ == "__main__":
    main()
