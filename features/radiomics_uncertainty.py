"""
Uncertainty-aware radiomics (feature level).

For each patient and modality we extract IBSI-compliant PyRadiomics features once on the
original image + outline and N more times under perturbations:
    - outline erosion / dilation by 1 voxel   (delineation uncertainty)
    - sub-voxel translation of the outline     (placement)
    - Gaussian intensity noise                 (acquisition noise)
    - resampling to +-10 % voxel size           (reconstruction)
Per patient this gives a feature mean mu and std sigma (aleatoric feature uncertainty used by
the model). Across patients, ICC(1,1) per feature keeps only robust features (ICC >= 0.75).

Inputs (from data/dicom_to_nifti.py v9):
    CT : <nifti>/<PID>/ct.nii.gz       + gtv.nii.gz
    PET: <nifti>/<PID>/pet_suv.nii.gz  + pet_gtv.nii.gz   (PET in its own space)

    python radiomics_uncertainty.py --nifti "D:\\Lung Cancer\\data\\nifti\\nsclc_radiogenomics" \
        --modality ct --n-perturb 10 --jobs 4 --out "D:\\Lung Cancer\\data\\features\\d1_ct.parquet"

Progress is saved per patient (<out>.partial.csv) so an interrupted run resumes.
"""
import argparse
import faulthandler
import traceback
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import SimpleITK as sitk

warnings.filterwarnings("ignore")

FILES = {"ct": ("ct.nii.gz", "gtv.nii.gz"), "pet": ("pet_suv.nii.gz", "pet_gtv.nii.gz")}
PARAMS = {
    "ct": {"setting": {"binWidth": 25, "resampledPixelSpacing": [1, 1, 1], "interpolator": "sitkBSpline",
                       "normalize": False, "resegmentRange": [-1000, 400], "label": 1,
                       "preCrop": True, "geometryTolerance": 1e-3},
           "imageType": {"Original": {}, "LoG": {"sigma": [1.0, 3.0]}, "Wavelet": {}}},
    "pet": {"setting": {"binWidth": 0.25, "resampledPixelSpacing": [3, 3, 3], "interpolator": "sitkBSpline",
                        "label": 1, "preCrop": True, "geometryTolerance": 1e-3},
            "imageType": {"Original": {}, "Wavelet": {}}},
}
MARGIN_MM = 25.0


def crop_to_mask(img, mask, margin_mm=MARGIN_MM):
    """Crop image+mask to the outline's bounding box plus a margin (makes perturbations fast)."""
    a = sitk.GetArrayFromImage(mask)
    zz, yy, xx = np.where(a > 0)
    sp = mask.GetSpacing()
    lo = [max(0, int(v.min() - margin_mm / s)) for v, s in ((xx, sp[0]), (yy, sp[1]), (zz, sp[2]))]
    hi = [min(n - 1, int(v.max() + margin_mm / s)) for v, s, n in
          ((xx, sp[0], a.shape[2]), (yy, sp[1], a.shape[1]), (zz, sp[2], a.shape[0]))]
    size = [h - l + 1 for l, h in zip(lo, hi)]
    return sitk.RegionOfInterest(img, size, lo), sitk.RegionOfInterest(mask, size, lo)


VOLUME_RANGE = (0.85, 1.15)  # outline volume adaptation: +-15 %, independent of tumour size


def adapt_volume(mask_arr, dist_arr, factor):
    """Grow/shrink an outline uniformly to `factor` x its volume.
    dist_arr: signed distance to the outline surface (negative inside, mm).
    Keeps the k voxels with the smallest signed distance, k = factor * original volume."""
    v = int(mask_arr.sum())
    k = int(np.clip(round(factor * v), 27, dist_arr.size - 1))
    flat = dist_arr.ravel()
    thr = np.partition(flat, k - 1)[k - 1]
    out = (dist_arr <= thr)
    if out.sum() > k:  # ties at the threshold: drop the excess deterministically
        extra = np.flatnonzero((flat == thr) & out.ravel())[: int(out.sum() - k)]
        out = out.ravel()
        out[extra] = False
        out = out.reshape(dist_arr.shape)
    return out.astype(np.uint8)


def perturb(img, mask, rng, spacing0):
    m_arr = sitk.GetArrayFromImage(mask)
    dist = sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(
        mask, insideIsPositive=False, squaredDistance=False, useImageSpacing=True))
    m = sitk.GetImageFromArray(adapt_volume(m_arr, dist, rng.uniform(*VOLUME_RANGE)))
    m.CopyInformation(mask)
    shift = rng.uniform(-0.5, 0.5, size=3) * np.array(img.GetSpacing())
    m = sitk.Resample(m, img, sitk.TranslationTransform(3, shift.tolist()), sitk.sitkNearestNeighbor, 0)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    noise_sd = 0.02 * (np.percentile(arr, 99) - np.percentile(arr, 1))
    noisy = sitk.GetImageFromArray(arr + rng.normal(0, noise_sd, arr.shape).astype(np.float32))
    noisy.CopyInformation(img)
    sp = float(spacing0 * rng.uniform(0.9, 1.1))
    return noisy, m, [sp, sp, sp]


def extract(img, mask, params):
    from radiomics import featureextractor, setVerbosity
    setVerbosity(60)
    if sitk.GetArrayFromImage(mask).sum() < 27:
        return None
    ex = featureextractor.RadiomicsFeatureExtractor(params)
    r = ex.execute(img, mask)
    return {k: float(v) for k, v in r.items() if not k.startswith("diagnostics")}


def one_patient(args):
    pid, folder, modality, n_perturb, seed = args
    img_f, msk_f = FILES[modality]
    rng = np.random.default_rng(seed)
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(2)  # keep parallel workers light
    # read in native type (CT int16 = half the memory of float32), crop to the tumour, then cast
    img = sitk.ReadImage(os.path.join(folder, img_f))
    mask = sitk.ReadImage(os.path.join(folder, msk_f), sitk.sitkUInt8)
    mask = sitk.Cast(mask > 0, sitk.sitkUInt8)
    if sitk.GetArrayFromImage(mask).sum() < 27:
        return pid, [], "outline too small"
    if (mask.GetSize() != img.GetSize() or mask.GetOrigin() != img.GetOrigin()
            or mask.GetSpacing() != img.GetSpacing()):
        mask = sitk.Resample(mask, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    img, mask = crop_to_mask(img, mask)
    img = sitk.Cast(img, sitk.sitkFloat32)
    base = PARAMS[modality]
    sp0 = base["setting"]["resampledPixelSpacing"][0]
    rows = []
    f0 = extract(img, mask, base)
    if f0 is None:
        return pid, [], "outline too small after resampling"
    rows.append({"PatientID": pid, "rep": 0, **f0})
    for r in range(1, n_perturb + 1):
        im, m, sp = perturb(img, mask, rng, sp0)
        prm = {"setting": {**base["setting"], "resampledPixelSpacing": sp}, "imageType": base["imageType"]}
        try:
            f = extract(im, m, prm)
        except Exception:
            f = None
        if f is not None:
            rows.append({"PatientID": pid, "rep": r, **f})
    return pid, rows, "ok"


def icc_1_1(x):
    """x: (n_subjects, k_repeats) -> one-way random ICC(1,1)."""
    n, k = x.shape
    gm = x.mean()
    msb = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
    msw = ((x - x.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw + 1e-12)


def summarise(df, icc_thr=0.75):
    """-> mu (patients x robust feats), sigma (same), icc (all feats)."""
    feats = [c for c in df.columns if c not in ("PatientID", "rep")]
    mu = df.groupby("PatientID")[feats].mean()
    sd = df.groupby("PatientID")[feats].std().fillna(0)
    k = int(df.groupby("PatientID").size().min())
    icc = {}
    if k >= 2:
        bal = df.groupby("PatientID").head(k).sort_values(["PatientID", "rep"])
        for f in feats:
            x = bal[f].values.reshape(-1, k)
            icc[f] = icc_1_1(x) if np.isfinite(x).all() and x.std() > 0 else np.nan
    icc = pd.Series(icc, dtype=float)
    keep = icc[icc >= icc_thr].index if len(icc) else feats
    return mu[keep], sd[keep], icc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifti", required=True)
    ap.add_argument("--modality", choices=["ct", "pet"], required=True)
    ap.add_argument("--n-perturb", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N patients")
    a = ap.parse_args()
    faulthandler.enable()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    partial = a.out + ".partial.csv"
    done = pd.read_csv(partial, dtype={"PatientID": str}) if os.path.exists(partial) else pd.DataFrame()
    done_ids = set(done["PatientID"]) if len(done) else set()

    img_f, msk_f = FILES[a.modality]
    todo = []
    for i, pid in enumerate(sorted(os.listdir(a.nifti))):
        d = os.path.join(a.nifti, pid)
        if pid in done_ids or not os.path.isdir(d):
            continue
        if os.path.exists(os.path.join(d, img_f)) and os.path.exists(os.path.join(d, msk_f)):
            todo.append((pid, d, a.modality, a.n_perturb, 1000 + i))
    if a.limit:
        todo = todo[: a.limit]
    print(f"{a.modality.upper()}: {len(done_ids)} patients already done, {len(todo)} to do, "
          f"{a.n_perturb} perturbations each, {a.jobs} parallel jobs", flush=True)

    def save(n, pid, rows, status):
        print(f"  [{n}/{len(todo)}] {pid:10s} {status} ({len(rows)} extractions)", flush=True)
        if rows:
            pd.DataFrame(rows).to_csv(partial, mode="a", header=not os.path.exists(partial), index=False)

    if a.jobs <= 1:  # sequential: real tracebacks, easier debugging, lowest memory
        for n, t in enumerate(todo, 1):
            print(f"  ... {t[0]}", flush=True)
            try:
                save(n, *one_patient(t))
            except Exception as e:
                print(f"  FAIL {t[0]} {type(e).__name__}: {e}", flush=True)
                traceback.print_exc()
    else:
        from concurrent.futures.process import BrokenProcessPool
        n, finished, broken = 0, set(), False
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            futs = {pool.submit(one_patient, t): t[0] for t in todo}
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                except BrokenProcessPool:
                    broken = True
                    break
                except Exception as e:
                    n += 1
                    finished.add(futs[fut])
                    print(f"  FAIL {futs[fut]} {type(e).__name__}: {e}", flush=True)
                    continue
                n += 1
                finished.add(res[0])
                save(n, *res)
        if broken:  # a worker died (usually out of memory): finish the rest one at a time
            rest = [t for t in todo if t[0] not in finished]
            print(f"  parallel workers crashed (likely memory) -> continuing {len(rest)} patients one at a time",
                  flush=True)
            for t in rest:
                n += 1
                try:
                    save(n, *one_patient(t))
                except Exception as e:
                    print(f"  FAIL {t[0]} {type(e).__name__}: {e}", flush=True)
    if not os.path.exists(partial):
        sys.exit("No patient succeeded - see the errors above.")

    df = pd.read_csv(partial, dtype={"PatientID": str})
    df.to_parquet(a.out)
    mu, sd, icc = summarise(df)
    stem = os.path.splitext(a.out)[0]
    mu.to_parquet(stem + "_mu.parquet")
    sd.to_parquet(stem + "_sigma.parquet")
    icc.to_frame("icc").to_csv(stem + "_icc.csv")
    print(f"\n{a.modality.upper()}: {mu.shape[0]} patients, {len(icc)} features, "
          f"{mu.shape[1]} robust (ICC >= 0.75)")
    if len(icc):
        print("ICC by feature class:")
        cls = icc.index.str.split("_").str[1]
        print(icc.groupby(cls).agg(["count", "median", lambda s: (s >= 0.75).mean()])
              .rename(columns={"<lambda_0>": "frac_robust"}).round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())
