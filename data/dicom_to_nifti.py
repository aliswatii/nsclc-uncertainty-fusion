"""
Convert downloaded DICOM (CT, PET, SEG/RTSTRUCT-free) into NIfTI per patient:

    <out>/<collection>/<PatientID>/ct.nii.gz
                                   pet_suv.nii.gz   (PET in SUVbw, resampled to the CT grid)
                                   gtv.nii.gz       (tumour mask from DICOM SEG, on the CT grid)
    <out>/<collection>_qc.csv      one row per patient: what was found, tumour volume, SUVmax

    python dicom_to_nifti.py --raw "D:\\Lung Cancer\\data\\raw_small" --out "D:\\Lung Cancer\\data\\nifti" \
        --collection nsclc_radiogenomics

Needs only: SimpleITK, pydicom, numpy, pandas   (no pydicom-seg)
"""
import argparse
import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk

try:
    from register import pet_tumour_mask, register_ct_to_ct
except ImportError:  # run as module
    from data.register import pet_tumour_mask, register_ct_to_ct

TUMOUR_WORDS = ("gtv", "tumor", "tumour", "nodule", "neoplasm", "lesion", "mass", "cancer")


def read_series(folder):
    """Read one image series with slices ordered by position along the slice normal.
    Files with a different matrix/orientation (scouts, extra recons) and duplicate positions are dropped."""
    files = glob.glob(os.path.join(folder, "*.dcm"))
    hdr = []
    for f in files:
        try:
            d = pydicom.dcmread(f, stop_before_pixels=True)
            iop = tuple(round(float(v), 3) for v in d.ImageOrientationPatient)
            ipp = [float(v) for v in d.ImagePositionPatient]
            hdr.append((f, (int(d.Rows), int(d.Columns), iop), ipp))
        except Exception:
            continue
    if not hdr:
        return None, None
    groups = {}
    for f, key, ipp in hdr:
        groups.setdefault(key, []).append((f, ipp))
    key, items = max(groups.items(), key=lambda kv: len(kv[1]))
    iop = np.array(key[2])
    normal = np.cross(iop[:3], iop[3:])
    items = sorted(items, key=lambda t: float(np.dot(normal, t[1])))
    ordered, last = [], None
    for f, ipp in items:
        pos = round(float(np.dot(normal, ipp)), 2)
        if pos != last:
            ordered.append(f)
            last = pos
    r = sitk.ImageSeriesReader()
    r.SetFileNames(ordered)
    return r.Execute(), ordered


def _t(s):
    s = str(s).split(".")[0]
    return datetime.strptime(s[:6].ljust(6, "0"), "%H%M%S")


def suv_factor(dcm_files):
    """Factor that turns the (rescaled) PET pixel values into body-weight SUV."""
    ds = pydicom.dcmread(dcm_files[0], stop_before_pixels=True)
    units = str(getattr(ds, "Units", "BQML")).upper()
    if units in ("GML", "SUV"):
        return 1.0, "already SUV"
    philips_suv = ds.get((0x7053, 0x1000))   # Philips: SUV scale factor
    philips_bq = ds.get((0x7053, 0x1009))    # Philips: activity concentration scale factor
    if units == "CNTS" and philips_suv is not None:
        try:
            return float(philips_suv.value), "Philips SUV scale factor"
        except Exception:
            pass
    to_bq = 1.0
    if units == "CNTS" and philips_bq is not None:
        to_bq = float(philips_bq.value)
    elif units != "BQML":
        return None, f"units={units} (not convertible)"
    try:
        rp = ds.RadiopharmaceuticalInformationSequence[0]
        dose = float(rp.RadionuclideTotalDose)
        half = float(rp.RadionuclideHalfLife)
        t0 = _t(rp.RadiopharmaceuticalStartTime)
        acq = min(_t(pydicom.dcmread(f, stop_before_pixels=True).AcquisitionTime)
                  for f in dcm_files[:: max(1, len(dcm_files) // 20)])
        ser = _t(getattr(ds, "SeriesTime", "")) if getattr(ds, "SeriesTime", None) else acq
        ref_t = min(acq, ser)
        dt = (ref_t - t0).total_seconds() % 86400
        decay_corr = str(getattr(ds, "DecayCorrection", "START")).upper()
        decayed = dose * np.exp(-np.log(2) * dt / half) if decay_corr == "START" else dose
        return to_bq * float(ds.PatientWeight) * 1000.0 / decayed, "computed (BQML)"
    except Exception as e:
        return None, f"SUV tags missing ({type(e).__name__})"


def read_seg(seg_file, ref):
    """DICOM SEG -> binary mask on the reference CT grid, using only pydicom."""
    ds = pydicom.dcmread(seg_file)
    segs = {int(s.SegmentNumber): str(getattr(s, "SegmentLabel", "")) for s in ds.SegmentSequence}
    # also look at the coded segment type (e.g. "Neoplasm"), not only the free-text label
    for sq in ds.SegmentSequence:
        try:
            code = str(sq.SegmentedPropertyTypeCodeSequence[0].CodeMeaning)
            segs[int(sq.SegmentNumber)] += f" [{code}]"
        except Exception:
            pass
    tumour = [n for n, lab in segs.items() if any(w in lab.lower() for w in TUMOUR_WORDS)]
    if not tumour and len(segs) == 1 and "lung" not in list(segs.values())[0].lower():
        tumour = list(segs)          # single unlabelled segment (e.g. 3D Slicer CT outline)
    all_labels = "; ".join(f"{n}:{lab}" for n, lab in sorted(segs.items()))
    if not tumour:                   # never fall back to a lung / organ segment
        empty = sitk.Image(ref.GetSize(), sitk.sitkUInt8)
        empty.CopyInformation(ref)
        return empty, "NO TUMOUR SEGMENT", 0, {"seg_labels_all": all_labels, "seg_frames_total": 0,
                                               "seg_frames_placed": 0, "seg_frames_outside": 0,
                                               "seg_type": "", "seg_nonzero_px": 0}
    pick = set(tumour)
    frames = ds.pixel_array
    if frames.ndim == 2:
        frames = frames[None]
    mask = np.zeros(sitk.GetArrayViewFromImage(ref).shape, np.uint8)  # z,y,x
    pffg = ds.PerFrameFunctionalGroupsSequence
    shared = ds.SharedFunctionalGroupsSequence[0] if "SharedFunctionalGroupsSequence" in ds else None

    def item(fg, name):
        if name in fg:
            return fg[name].value[0]
        if shared is not None and name in shared:
            return shared[name].value[0]
        return None

    placed, total, out_z = 0, 0, []
    for i, fg in enumerate(pffg):
        sid = item(fg, "SegmentIdentificationSequence")
        num = int(sid.ReferencedSegmentNumber) if sid is not None else min(segs)
        if num not in pick:
            continue
        total += 1
        pp = item(fg, "PlanePositionSequence")
        if pp is None:
            continue
        pos = [float(v) for v in pp.ImagePositionPatient]
        x0, y0, z = ref.TransformPhysicalPointToIndex(pos)
        fr = frames[i] > 0
        if not (0 <= z < mask.shape[0]):
            out_z.append(round(pos[2], 1))
            continue
        ys, xs = slice(max(y0, 0), min(y0 + fr.shape[0], mask.shape[1])), \
                 slice(max(x0, 0), min(x0 + fr.shape[1], mask.shape[2]))
        sub = fr[ys.start - y0: ys.stop - y0, xs.start - x0: xs.stop - x0]
        mask[z, ys, xs] |= sub.astype(np.uint8)
        placed += 1
    out = sitk.GetImageFromArray(mask)
    out.CopyInformation(ref)
    diag = {"seg_labels_all": all_labels, "seg_tumour_segments": len(pick), "seg_frames_total": total, "seg_frames_placed": placed,
            "seg_frames_outside": len(out_z), "seg_type": str(getattr(ds, "SegmentationType", "")),
            "seg_nonzero_px": int((frames > 0).sum())}
    if out_z:
        z0 = ref.TransformIndexToPhysicalPoint((0, 0, 0))[2]
        z1 = ref.TransformIndexToPhysicalPoint((0, 0, ref.GetSize()[2] - 1))[2]
        diag["seg_z_range"] = f"{min(out_z)}..{max(out_z)} vs grid {z0:.1f}..{z1:.1f}"
    return out, " + ".join(segs[n] for n in sorted(pick)), placed, diag


def _series_index(pdir):
    """uid -> (modality, folder, n_files, description)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(pdir, "*", "*"))):
        mod, _, uid = os.path.basename(f).partition("_")
        files = glob.glob(os.path.join(f, "*.dcm"))
        if not files:
            continue
        try:
            desc = str(pydicom.dcmread(files[0], stop_before_pixels=True).get("SeriesDescription", ""))
        except Exception:
            desc = ""
        out[uid] = (mod, f, len(files), desc)
    return out


def _seg_ref(seg_file):
    ds = pydicom.dcmread(seg_file, stop_before_pixels=True)
    try:
        return str(ds.ReferencedSeriesSequence[0].SeriesInstanceUID)
    except Exception:
        return None


def _rank_pet_seg(desc):
    d = desc.lower()
    return -(2 * ("radiologist" in d) + ("corrected" in d) + ("tumor" in d or "tumour" in d))


def convert_patient(pdir, odir):
    """CT and PET are each kept in their OWN space with their OWN tumour outline:
         ct.nii.gz + gtv.nii.gz           (diagnostic CT + outline drawn on it)
         pet_suv.nii.gz + pet_gtv.nii.gz  (PET in SUV + outline drawn on the PET)
       Features are fused per modality later, so no PET->CT registration is needed."""
    import re
    os.makedirs(odir, exist_ok=True)
    for old in ("ct.nii.gz", "gtv.nii.gz", "pet_suv.nii.gz", "pet_gtv.nii.gz"):  # remove stale outputs
        if os.path.exists(os.path.join(odir, old)):
            os.remove(os.path.join(odir, old))
    row = {"has_ct": False, "has_pet": False, "has_seg": False, "has_pet_seg": False}
    ser = _series_index(pdir)
    by_mod = lambda m: {u: v for u, v in ser.items() if v[0] == m}  # noqa: E731
    cts, pts, segs = by_mod("CT"), by_mod("PT"), by_mod("SEG")
    nac = re.compile(r"no[_\s-]?ac|nac|uncorr|non[_\s-]?ac|mip")

    ct_segs, pet_segs = [], []
    for u, (_, folder, _, desc) in segs.items():
        f = glob.glob(os.path.join(folder, "*.dcm"))[0]
        ref = _seg_ref(f)
        if ref in cts:
            ct_segs.append((f, ref, desc))
        elif ref in pts:
            pet_segs.append((f, ref, desc))

    # ---------------- CT  (missing CT is allowed: patient keeps PET / omics / clinical)
    # original expert outlines first, AI ("AIMI") outlines only as fallback
    ct_segs.sort(key=lambda t: ("aimi" in t[2].lower(), " ai " in f" {t[2].lower()} "))
    if ct_segs:
        ct_seg_file, ct_uid, _ = ct_segs[0]
    elif cts:
        ct_seg_file, ct_uid = None, max(cts, key=lambda u: cts[u][2])
    else:
        ct_seg_file, ct_uid = None, None
        row["ct_missing_reason"] = "no CT downloaded"
    if ct_uid:
        ct, _ = read_series(cts[ct_uid][1])
        row.update(has_ct=True, ct_slices=ct.GetSize()[2],
                   ct_spacing="x".join(f"{v:.2f}" for v in ct.GetSpacing()))
        sitk.WriteImage(ct, os.path.join(odir, "ct.nii.gz"))
        if ct_seg_file:
            for f_seg, ref_seg, desc_seg in [t for t in ct_segs if t[1] == ct_uid]:
                m, label, placed, diag = read_seg(f_seg, ct)
                if sitk.GetArrayViewFromImage(m).any():
                    row["ct_seg_desc"] = desc_seg
                    break
            vox = float(np.prod(ct.GetSpacing())) / 1000.0
            arr = sitk.GetArrayViewFromImage(m)
            row.update(has_seg=True, seg_label=label, gtv_ml=round(float(arr.sum()) * vox, 2), **diag)
            if arr.any():
                c = sitk.GetArrayViewFromImage(ct)
                row["gtv_mean_hu"] = round(float(c[arr > 0].mean()), 0)
            sitk.WriteImage(m, os.path.join(odir, "gtv.nii.gz"))
        else:
            row["ct_missing_reason"] = "no tumour outline on CT"

    # ---------------- PET (native space)
    pet_seg_file = None
    if pet_segs:
        pet_segs.sort(key=lambda t: _rank_pet_seg(t[2]))
        pet_seg_file, pet_uid, pet_seg_desc = pet_segs[0]
        row["pet_seg_desc"] = pet_seg_desc
    else:
        ac = [u for u in pts if not nac.search(pts[u][3].lower())]
        pet_uid = max(ac, key=lambda u: pts[u][2]) if ac else None
    if pet_uid and nac.search(pts[pet_uid][3].lower()):
        row["pet_missing_reason"] = "only non-attenuation-corrected PET"
        pet_uid = None
    if pet_uid is None and "pet_missing_reason" not in row:
        row["pet_missing_reason"] = "no PET series"
    if pet_uid:
        pet_raw, files = read_series(pts[pet_uid][1])
        f, note = suv_factor(files) if pet_raw is not None else (None, "unreadable")
        row["pet_note"] = note
        if f is None:
            row["pet_missing_reason"] = f"no SUV conversion: {note}"
        else:
            pet = sitk.Cast(pet_raw, sitk.sitkFloat32) * f
            sitk.WriteImage(pet, os.path.join(odir, "pet_suv.nii.gz"))
            a = sitk.GetArrayViewFromImage(pet)
            row.update(has_pet=True, pet_desc=pts[pet_uid][3],
                       pet_body_median_suv=round(float(np.median(a[a > 0.1])), 2) if (a > 0.1).any() else None)
            if pet_seg_file:
                pm, plabel, pplaced, pdiag = read_seg(pet_seg_file, pet_raw)
                row["pet_seg_labels_all"] = pdiag.get("seg_labels_all")
                parr = sitk.GetArrayViewFromImage(pm) > 0
                pvox = float(np.prod(pet.GetSpacing())) / 1000.0
                row.update(has_pet_seg=True, pet_seg_label=plabel,
                           pet_gtv_ml=round(float(parr.sum()) * pvox, 2),
                           suvmax_pet_gtv=round(float(a[parr].max()), 2) if parr.any() else None,
                           suvmean_pet_gtv=round(float(a[parr].mean()), 2) if parr.any() else None)
                smax = float(a[parr].max()) if parr.any() else None
                if parr.any() and smax >= 1.0 and row.get("pet_body_median_suv") is not None:
                    sitk.WriteImage(pm, os.path.join(odir, "pet_gtv.nii.gz"))
                    if row["pet_gtv_ml"] > 300:
                        row["pet_flag"] = "very large PET-GTV: check AI outline"
                elif parr.any():
                    row["has_pet_seg"] = False
                    row["pet_missing_reason"] = f"implausible SUV (SUVmax in outline {smax:.2f})"
                else:
                    row["has_pet_seg"] = False
                    row["pet_missing_reason"] = f"PET outline has no tumour segment ({row['pet_seg_labels_all']})"
            else:
                row["pet_missing_reason"] = "PET present but no tumour outline on PET"
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--collection", required=True)
    a = ap.parse_args()
    print("dicom_to_nifti v9 (original CT outline first, AI fallback; tumour segments only; CT and PET each in own space with own outline; no registration)", flush=True)
    root = os.path.join(a.raw, a.collection)
    rows = []
    pids = sorted(os.listdir(root))
    for i, pid in enumerate(pids, 1):
        try:
            r = convert_patient(os.path.join(root, pid), os.path.join(a.out, a.collection, pid))
        except Exception as e:  # keep going; failures are listed in the QC table
            r = {"error": f"{type(e).__name__}: {e}"}
        r["PatientID"] = pid
        msg = [f"[{i}/{len(pids)}] {pid:12s}"]
        if r.get("gtv_ml") is not None:
            msg.append(f"CT-GTV={r['gtv_ml']:.1f}ml HU={r.get('gtv_mean_hu', float('nan')):.0f}")
            if not r["gtv_ml"]:
                msg.append(f"(seg frames {r.get('seg_frames_placed')}/{r.get('seg_frames_total')}, "
                           f"nonzero px {r.get('seg_nonzero_px')}, type {r.get('seg_type')}"
                           f"{', z ' + r['seg_z_range'] if r.get('seg_z_range') else ''})")
        elif r.get("ct_missing_reason"):
            msg.append(f"[CT missing: {r['ct_missing_reason']}]")
        if r.get("has_pet"):
            msg.append(f"PET bodySUV~{r.get('pet_body_median_suv')}")
        if r.get("has_pet_seg") and r.get("suvmax_pet_gtv") is not None:
            msg.append(f"PET-GTV={r['pet_gtv_ml']:.1f}ml SUVmax={r['suvmax_pet_gtv']:.1f}")
        if r.get("pet_flag"):
            msg.append(f"<{r['pet_flag']}>")
        if r.get("pet_missing_reason"):
            msg.append(f"[PET missing: {r['pet_missing_reason']}]")
        if r.get("error"):
            msg.append(r["error"])
        print(" ".join(msg), flush=True)
        rows.append(r)
    qc = pd.DataFrame(rows).set_index("PatientID")
    qc_path = os.path.join(a.out, f"{a.collection}_qc.csv")
    qc.to_csv(qc_path)
    print(f"\nQC table: {qc_path}")
    print(qc.reindex(columns=["has_ct", "has_seg", "has_pet", "has_pet_seg"]).fillna(False).astype(bool).sum().to_string())
    if "gtv_ml" in qc:
        print("GTV volume ml:", qc["gtv_ml"].describe().round(1).to_dict())
    for c in ("suvmax_pet_gtv", "pet_body_median_suv", "gtv_mean_hu"):
        if c in qc:
            print(c, qc[c].describe().round(2).to_dict())
    if "pet_missing_reason" in qc:
        print("PET treated as missing:", qc["pet_missing_reason"].notna().sum())

