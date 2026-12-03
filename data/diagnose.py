"""Print what is inside a few patients' DICOM folders (series, slice geometry, PET units, lungs found)."""
import glob
import os
import sys

import numpy as np
import pydicom

ROOT = os.path.join(os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data"), "raw_small", "nsclc_radiogenomics")
PIDS = sys.argv[1:] or ["AMC-012", "R01-001", "R01-002"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

for pid in PIDS:
    print("=" * 100)
    print(pid)
    for study in sorted(glob.glob(os.path.join(ROOT, pid, "*"))):
        print(f"  study ...{os.path.basename(study)[-12:]}")
        for ser in sorted(glob.glob(os.path.join(study, "*"))):
            files = glob.glob(os.path.join(ser, "*.dcm"))
            mod = os.path.basename(ser).split("_")[0]
            h = [pydicom.dcmread(f, stop_before_pixels=True) for f in files[:400]]
            d0 = h[0]
            line = (f"    {mod:4s} n={len(files):4d} desc='{d0.get('SeriesDescription', '')}' "
                    f"FoR=...{str(d0.get('FrameOfReferenceUID', ''))[-8:]}")
            if mod in ("CT", "PT"):
                z = sorted(float(x.ImagePositionPatient[2]) for x in h if "ImagePositionPatient" in x)
                dz = np.diff(z) if len(z) > 1 else np.array([0])
                types = {str(x.get("ImageType", "")) for x in h}
                line += (f" z={z[0]:.0f}..{z[-1]:.0f} dz(median/max)={np.median(dz):.2f}/{dz.max():.1f} "
                         f"rows={d0.get('Rows')} acq#={len({str(x.get('AcquisitionNumber')) for x in h})} "
                         f"ImageType={list(types)[:3]}")
            if mod == "PT":
                rp = d0.get("RadiopharmaceuticalInformationSequence", [None])[0]
                line += (f"\n         Units={d0.get('Units')} DecayCorr={d0.get('DecayCorrection')} "
                         f"CorrectedImage={d0.get('CorrectedImage')} Weight={d0.get('PatientWeight')} "
                         f"Dose={getattr(rp, 'RadionuclideTotalDose', None)} "
                         f"HalfLife={getattr(rp, 'RadionuclideHalfLife', None)} "
                         f"InjTime={getattr(rp, 'RadiopharmaceuticalStartTime', None)} "
                         f"SeriesTime={d0.get('SeriesTime')} AcqTime={d0.get('AcquisitionTime')} "
                         f"Rescale={d0.get('RescaleSlope')} Manufacturer={d0.get('Manufacturer')}")
            if mod == "SEG":
                try:
                    line += f" refSeries=...{str(d0.ReferencedSeriesSequence[0].SeriesInstanceUID)[-8:]}"
                except Exception:
                    pass
            print(line + f"  uid=...{os.path.basename(ser)[-8:]}")
    # lung detection on every CT
    try:
        import SimpleITK as sitk
        from register import lung_mask
        for ser in sorted(glob.glob(os.path.join(ROOT, pid, "*", "CT_*"))):
            r = sitk.ImageSeriesReader()
            r.SetFileNames(r.GetGDCMSeriesFileNames(ser))
            img = r.Execute()
            m = lung_mask(img)
            ml = 0 if m is None else float(sitk.GetArrayViewFromImage(m).sum()) * 27 / 1000
            print(f"    lungs on CT ...{ser[-8:]}: {ml:.0f} ml  size={img.GetSize()} spacing="
                  f"{tuple(round(s, 2) for s in img.GetSpacing())}")
    except Exception as e:
        print("    lung check failed:", e)
