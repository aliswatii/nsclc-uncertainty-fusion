"""
Deep CT features from the pretrained Foundation Model for Cancer Imaging Biomarkers (FMCIB;
Pai et al., Nature Machine Intelligence 2024). The encoder is used FROZEN (no training on our data).

For every patient with ct.nii.gz + gtv.nii.gz:
  - seed point = tumour centroid (physical coordinates, from the CT outline)
  - plus N jittered seeds (+-JITTER_MM in x/y/z) -> per-patient feature mean and spread,
    i.e. the same feature-level uncertainty treatment as the handcrafted radiomics
FMCIB crops a 50 mm cube around each seed and returns a feature vector.

Outputs (in --out folder):
  d1_fmcib.parquet (all rows), d1_fmcib_mu.parquet, d1_fmcib_sigma.parquet, d1_fmcib_icc.csv

    python fmcib_features.py --nifti "D:\\Lung Cancer\\data\\nifti\\nsclc_radiogenomics" \
        --out "D:\\Lung Cancer\\data\\features"
"""
import argparse
import os

import numpy as np
import pandas as pd

# NOTE: SimpleITK (seed step) and ITK (used inside FMCIB's image loader) must never be loaded into the
# same process on Windows (silent native crash). The three stages therefore run as separate processes.

JITTER_MM = 4.0


def icc_1_1(x):
    n, k = x.shape
    gm = x.mean()
    msb = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
    msw = ((x - x.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw + 1e-12)


def summarise(df, icc_thr=0.75):
    """Same as features/radiomics_uncertainty.summarise (copied to avoid importing SimpleITK)."""
    feats = [c for c in df.columns if c not in ("PatientID", "rep")]
    mu = df.groupby("PatientID")[feats].mean()
    sd = df.groupby("PatientID")[feats].std().fillna(0)
    k = int(df.groupby("PatientID").size().min())
    bal = df.groupby("PatientID").head(k).sort_values(["PatientID", "rep"])
    icc = pd.Series({f: (icc_1_1(bal[f].values.reshape(-1, k)) if bal[f].std() > 0 else np.nan) for f in feats})
    keep = icc[icc >= icc_thr].index
    return mu[keep], sd[keep], icc


def centroid_mm(mask_path):
    import SimpleITK as sitk
    m = sitk.ReadImage(mask_path, sitk.sitkUInt8)
    a = sitk.GetArrayFromImage(m)
    idx = np.argwhere(a > 0)
    if len(idx) == 0:
        return None
    zyx = idx.mean(0)
    return np.array(m.TransformContinuousIndexToPhysicalPoint(zyx[::-1].tolist()))


def make_patch(ct, seed_lps):
    """Reproduces FMCIB's preprocessing without ITK (fmcib/preprocessing/__init__.py, get_transforms):
    (HU+1024)/3072 -> 1 mm isotropic, linear -> LPS orientation -> 50 mm cube centred on the seed
    -> array order (z, y, x) -> outside the scan = 0 (i.e. -1024 HU)."""
    import SimpleITK as sitk
    size = 50
    origin = [float(c - size // 2) for c in seed_lps]   # voxel index 25 sits on the seed, as in FMCIB
    patch = sitk.Resample(ct, [size] * 3, sitk.Transform(), sitk.sitkLinear, origin, (1.0, 1.0, 1.0),
                          (1, 0, 0, 0, 1, 0, 0, 0, 1), -1024.0, sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(patch)                    # (z, y, x)
    return ((arr + 1024.0) / 3072.0).astype(np.float16)


def stage_seeds(a):
    """Seeds + 50 mm patches (SimpleITK only)."""
    import SimpleITK as sitk
    rng = np.random.default_rng(0)
    rows, patches = [], []
    pids = sorted(os.listdir(a.nifti))
    for i, pid in enumerate(pids, 1):
        d = os.path.join(a.nifti, pid)
        ct_p, gtv = os.path.join(d, "ct.nii.gz"), os.path.join(d, "gtv.nii.gz")
        if not (os.path.exists(ct_p) and os.path.exists(gtv)):
            continue
        c = centroid_mm(gtv)
        if c is None:
            continue
        ct = sitk.ReadImage(ct_p, sitk.sitkFloat32)
        seeds = [c] + [c + rng.uniform(-JITTER_MM, JITTER_MM, 3) for _ in range(a.n_jitter)]
        for rep, s_ in enumerate(seeds):
            rows.append({"PatientID": pid, "rep": rep, "image_path": ct_p,
                         "coordX": float(s_[0]), "coordY": float(s_[1]), "coordZ": float(s_[2])})
            patches.append(make_patch(ct, s_))
        if i % 20 == 0:
            print(f"  patches: {i}/{len(pids)} patients", flush=True)
    seeds_df = pd.DataFrame(rows)
    seeds_df.to_csv(os.path.join(a.out, f"{a.prefix}_fmcib_seeds.csv"), index=False)
    P = np.stack(patches)
    np.save(os.path.join(a.out, f"{a.prefix}_fmcib_patches.npy"), P)
    print(f"{seeds_df.PatientID.nunique()} patients, {len(seeds_df)} patches {P.shape}, "
          f"value range {float(P.min()):.2f}..{float(P.max()):.2f} (expected ~0..1)", flush=True)


def stage_extract(a):
    """Frozen FMCIB encoder on the prepared patches (torch only; no ITK, no SimpleITK)."""
    import faulthandler
    faulthandler.enable()
    import torch
    from fmcib.models import fmcib_model  # loads model_weights.torch from the current folder (code\)
    model = fmcib_model(eval_mode=True)
    P = np.load(os.path.join(a.out, f"{a.prefix}_fmcib_patches.npy"))
    out = []
    with torch.no_grad():
        for i in range(0, len(P), a.batch_size):
            x = torch.from_numpy(P[i:i + a.batch_size].astype(np.float32)).unsqueeze(1)  # (B,1,50,50,50)
            out.append(model(x).reshape(len(x), -1).numpy())
            if (i // a.batch_size) % 20 == 0:
                print(f"  extracted {i + len(x)}/{len(P)}", flush=True)
    F = np.concatenate(out)
    pd.DataFrame(F, columns=[f"pred_{j}" for j in range(F.shape[1])]).to_parquet(
        os.path.join(a.out, f"{a.prefix}_fmcib_raw.parquet"))
    print(f"FMCIB returned {F.shape[1]} features for {len(F)} patches", flush=True)


def stage_summary(a):
    seeds_df = pd.read_csv(os.path.join(a.out, f"{a.prefix}_fmcib_seeds.csv"))
    feats = pd.read_parquet(os.path.join(a.out, f"{a.prefix}_fmcib_raw.parquet"))
    fcols = [c for c in feats.columns if c not in seeds_df.columns]
    feats = pd.concat([seeds_df[["PatientID", "rep"]].reset_index(drop=True),
                       feats[fcols].reset_index(drop=True)], axis=1)
    feats.columns = ["PatientID", "rep"] + [f"fmcib_{i}" for i in range(len(fcols))]
    feats.to_parquet(os.path.join(a.out, f"{a.prefix}_fmcib.parquet"))
    mu, sd, icc = summarise(feats)
    mu.to_parquet(os.path.join(a.out, f"{a.prefix}_fmcib_mu.parquet"))
    sd.to_parquet(os.path.join(a.out, f"{a.prefix}_fmcib_sigma.parquet"))
    icc.to_frame("icc").to_csv(os.path.join(a.out, f"{a.prefix}_fmcib_icc.csv"))
    print(f"FMCIB: {mu.shape[0]} patients, {len(icc)} features, {mu.shape[1]} robust (ICC >= 0.75); "
          f"median ICC {icc.median():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["seeds", "extract", "summary"], required=True)
    ap.add_argument("--nifti", default=os.path.join(os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data"), "nifti", "nsclc_radiogenomics"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data"), "features"))
    ap.add_argument("--n-jitter", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--prefix", default="d1", help="file prefix (d1 = NSCLC-Radiogenomics, lung1 = Lung1)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"seeds": stage_seeds, "extract": stage_extract, "summary": stage_summary}[a.stage](a)


if __name__ == "__main__":
    main()
