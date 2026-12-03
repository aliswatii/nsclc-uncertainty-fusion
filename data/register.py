"""
Register the CT acquired with the PET (PET/CT session) to the diagnostic CT, so the
same rigid transform can carry the PET (and any PET-drawn outline) onto the CT grid.

Initialisation: align lung centroids (robust even when the PET/CT covers the whole body
and the diagnostic CT only the chest). Refinement: rigid Mattes-MI inside a dilated lung
mask. Quality: Dice of the two lung masks after registration (reported in the QC table).
"""
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi


def resample_iso(img, mm, interp=sitk.sitkLinear, default=-1024.0):
    sp, sz = img.GetSpacing(), img.GetSize()
    new_sz = [max(1, int(round(sz[i] * sp[i] / mm))) for i in range(3)]
    return sitk.Resample(img, new_sz, sitk.Transform(), interp, img.GetOrigin(), (mm, mm, mm),
                         img.GetDirection(), default, img.GetPixelID())


def lung_components(air_in_body, vox_ml, min_ml=150.0):
    """Pick lung components from enclosed-air components (z,y,x array).
    Lungs = the largest component plus any other big component that overlaps it in z
    (left/right lung when not joined). Bowel/stomach gas sits below the lungs and is dropped."""
    lab, n = ndi.label(air_in_body)
    if n == 0:
        return None
    idx = np.arange(1, n + 1)
    sizes = ndi.sum(air_in_body, lab, idx) * vox_ml
    order = idx[np.argsort(sizes)[::-1]]
    big = order[0]
    if sizes[big - 1] < min_ml:
        return None
    zs = np.where((lab == big).any(axis=(1, 2)))[0]
    z0, z1 = zs.min(), zs.max()
    keep = [big]
    for c in order[1:4]:
        if sizes[c - 1] < max(min_ml, 0.25 * sizes[big - 1]):
            break
        zc = np.where((lab == c).any(axis=(1, 2)))[0]
        overlap = (min(z1, zc.max()) - max(z0, zc.min()) + 1) / (zc.max() - zc.min() + 1)
        if overlap > 0.6:
            keep.append(c)
    return np.isin(lab, keep)


def lung_mask(ct, mm=3.0):
    """Binary lung mask on a `mm` isotropic grid (per-slice hole filling of the body)."""
    img = resample_iso(sitk.Cast(ct, sitk.sitkFloat32), mm)
    a = sitk.GetArrayFromImage(img)
    body = a > -500
    air = np.zeros_like(body)
    for z in range(a.shape[0]):
        if body[z].any():
            air[z] = ndi.binary_fill_holes(body[z]) & ~body[z]
    air = ndi.binary_opening(air, iterations=1)  # cut thin bridges (trachea to bowel etc.)
    lungs = lung_components(air, mm ** 3 / 1000.0)
    if lungs is None:
        return None
    m = sitk.GetImageFromArray(lungs.astype(np.uint8))
    m.CopyInformation(img)
    return m


def centroid(mask):
    idx = np.argwhere(sitk.GetArrayViewFromImage(mask) > 0).mean(0)[::-1]  # x,y,z
    return np.array(mask.TransformContinuousIndexToPhysicalPoint(idx.tolist()))


def dice(a, b):
    a, b = sitk.GetArrayViewFromImage(a) > 0, sitk.GetArrayViewFromImage(b) > 0
    return 2.0 * (a & b).sum() / max(1, a.sum() + b.sum())


def register_ct_to_ct(fixed_ct, moving_ct, mm=3.0):
    """Returns (transform fixed->moving, lung Dice, note). Use with sitk.Resample(moving_space_img, fixed_ct, tx)."""
    lf, lm = lung_mask(fixed_ct, mm), lung_mask(moving_ct, mm)
    if lf is None or lm is None:
        return None, None, "lungs not found"
    cf, cm = centroid(lf), centroid(lm)
    init = sitk.Euler3DTransform()
    init.SetCenter(cf.tolist())
    t0 = cm - cf
    # coarse search of shifts around the centroid alignment, scored by lung Dice
    best = (-1.0, t0)
    for dz in np.arange(-45, 46, 6):
        init.SetTranslation((t0 + [0, 0, dz]).tolist())
        d = dice(lf, sitk.Resample(lm, lf, init, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8))
        if d > best[0]:
            best = (d, t0 + [0, 0, dz])
    tz = best[1]
    for dx in (-12, -6, 0, 6, 12):
        for dy in (-12, -6, 0, 6, 12):
            init.SetTranslation((tz + [dx, dy, 0]).tolist())
            d = dice(lf, sitk.Resample(lm, lf, init, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8))
            if d > best[0]:
                best = (d, tz + [dx, dy, 0])
    init.SetTranslation(np.asarray(best[1], float).tolist())

    f = sitk.Clamp(resample_iso(sitk.Cast(fixed_ct, sitk.sitkFloat32), mm), sitk.sitkFloat32, -1000, 400)
    m = sitk.Clamp(resample_iso(sitk.Cast(moving_ct, sitk.sitkFloat32), mm), sitk.sitkFloat32, -1000, 400)
    roi = sitk.BinaryDilate(lf, [5, 5, 5])

    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricFixedMask(roi)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.3, seed=7)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=300,
                                               relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([2, 1])
    R.SetSmoothingSigmasPerLevel([1, 0])
    R.SetInitialTransform(init, inPlace=False)
    try:
        tx = R.Execute(f, m)
    except Exception as e:
        tx = init
        note = f"MI failed ({type(e).__name__}); centroid only"
    else:
        note = "ok"
    lm_on_f = sitk.Resample(lm, lf, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    d0 = dice(lf, sitk.Resample(lm, lf, init, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8))
    d1 = dice(lf, lm_on_f)
    if d1 < d0:  # refinement made it worse: keep the centroid alignment
        tx, d1, note = init, d0, "centroid only (MI worse)"
    return tx, round(float(d1), 3), note


def pet_tumour_mask(pet_on_ct, gtv, margin_mm=10.0, frac=0.4):
    """PET tumour = voxels >= frac*SUVmax inside the CT GTV dilated by margin (absorbs breathing
    motion / residual misregistration), keeping the component that holds the hottest voxel."""
    sp = gtv.GetSpacing()
    r = [max(1, int(np.ceil(margin_mm / s))) for s in sp]
    region = sitk.GetArrayFromImage(sitk.BinaryDilate(gtv, r)) > 0
    p = sitk.GetArrayFromImage(pet_on_ct)
    if not region.any():
        return None, None
    vals = np.where(region, p, -np.inf)
    zmax = np.unravel_index(np.argmax(vals), vals.shape)
    suvmax = float(p[zmax])
    cand = region & (p >= frac * suvmax)
    lab, _ = ndi.label(cand)
    out = (lab == lab[zmax]).astype(np.uint8)
    img = sitk.GetImageFromArray(out)
    img.CopyInformation(gtv)
    return img, suvmax
