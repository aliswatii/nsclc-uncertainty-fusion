"""QC pictures + numbers after dicom_to_nifti.py v6 (CT and PET each in their own space).

D:\\Lung Cancer\\data\\qc_png\\<PID>.png:
  top:    CT axial / coronal through the CT tumour with the CT outline (red)
  bottom: PET axial through the PET tumour with the PET outline (cyan), PET coronal MIP
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import SimpleITK as sitk  # noqa: E402

ROOT = os.path.join(os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data"), "nifti", "nsclc_radiogenomics")
OUT = os.path.join(os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data"), "qc_png")
os.makedirs(OUT, exist_ok=True)


def arr(p):
    return sitk.GetArrayFromImage(sitk.ReadImage(p)) if os.path.exists(p) else None


def centre(m, shape):
    return [int(v) for v in np.argwhere(m).mean(0)] if m is not None and m.any() else [s // 2 for s in shape]


for pid in sys.argv[1:] or ["R01-001", "R01-002", "R01-003", "R01-004", "AMC-012"]:
    d = os.path.join(ROOT, pid)
    c, g = arr(os.path.join(d, "ct.nii.gz")), arr(os.path.join(d, "gtv.nii.gz"))
    p, pg = arr(os.path.join(d, "pet_suv.nii.gz")), arr(os.path.join(d, "pet_gtv.nii.gz"))
    print("=" * 70)
    print(pid, "| files:", [f for f in ("ct", "gtv", "pet_suv", "pet_gtv") if os.path.exists(os.path.join(d, f + ".nii.gz"))])
    fig, ax = plt.subplots(2, 2, figsize=(11, 10))
    ax = ax.ravel()
    if c is not None:
        z, y, x = centre(g > 0 if g is not None else None, c.shape)
        if g is not None and g.any():
            print(f"  CT GTV {int((g > 0).sum())} vox, mean HU {c[g > 0].mean():.0f}")
        ax[0].imshow(c[z], cmap="gray", vmin=-1000, vmax=400); ax[0].set_title(f"CT axial z={z}")
        ax[1].imshow(c[:, y, :][::-1], cmap="gray", vmin=-1000, vmax=400, aspect="auto"); ax[1].set_title("CT coronal")
        if g is not None and g.any():
            ax[0].contour(g[z] > 0, [0.5], colors="r"); ax[1].contour((g[:, y, :] > 0)[::-1], [0.5], colors="r")
    if p is not None:
        vmax = max(1e-3, float(np.percentile(p, 99.5)))
        body = p > 0.1
        print(f"  PET SUV: max {p.max():.1f}, p99.5 {vmax:.1f}, median in body {np.median(p[body]) if body.any() else float('nan'):.2f}"
              "  (healthy: body ~0.5-1.5, brain/bladder high)")
        z, y, x = centre(pg > 0 if pg is not None else None, p.shape)
        ax[2].imshow(p[z], cmap="hot", vmin=0, vmax=vmax); ax[2].set_title(f"PET SUV axial z={z}")
        ax[3].imshow(p.max(1)[::-1], cmap="hot", vmin=0, vmax=vmax, aspect="auto"); ax[3].set_title("PET MIP (coronal)")
        if pg is not None and pg.any():
            print(f"  PET GTV {int((pg > 0).sum())} vox, SUVmax {p[pg > 0].max():.1f}, SUVmean {p[pg > 0].mean():.1f}")
            ax[2].contour(pg[z] > 0, [0.5], colors="c"); ax[3].contour((pg > 0).max(1)[::-1], [0.5], colors="c")
    for a in ax:
        a.axis("off")
    fig.suptitle(pid)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{pid}.png"), dpi=65)
    plt.close(fig)
