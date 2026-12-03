"""
Build the model-ready cohort for NSCLC-Radiogenomics (D1).

Output folder (default D:\\Lung Cancer\\data\\cohorts\\D1):
  clinical.csv      PatientID, time_days, event, egfr, kras, recurrence, age, male, t_stage, n_stage,
                    adeno, smoker, pack_years
  ct_mu.parquet / ct_sigma.parquet     robust, de-duplicated CT radiomics (mean / perturbation SD)
  pet_mu.parquet / pet_sigma.parquet   same for PET
  gene.parquet      log2(FPKM+1), genes expressed in >= 50 % of the 130 RNA-seq patients
  summary.txt       counts per modality and label

Survival time is measured from the CT date (time origin = imaging), to date of death or last
known alive. Feature pruning uses no outcome information (unsupervised), so it cannot leak labels.
"""
import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.environ.get("UGMRF_DATA", r"D:\Lung Cancer\data")


def map_stage(s, prefix):
    s = str(s).strip().upper()
    if not s.startswith(prefix):
        return np.nan
    rest = s[1:]
    if rest.startswith("IS"):
        return 0.0
    return float(rest[0]) if rest[:1].isdigit() else np.nan


def mut(x):
    x = str(x).lower()
    return 1.0 if x == "mutant" else 0.0 if x == "wildtype" else np.nan


GRADE = {"G1 Well differentiated": 1.0, "Other, Type I: Well to moderately differentiated": 1.5,
         "G2 Moderately differentiated": 2.0, "Other, Type II: Moderately to poorly differentiated": 2.5,
         "G3 Poorly differentiated": 3.0}
GG = {"0%": 0.0, ">0 - 25%": 12.5, "25 - 50%": 37.5, "50 - 75%": 62.5, "75 - < 100%": 87.5, "100%": 100.0}


def yes_no(series, yes, no):
    s = series.astype(str).str.strip().str.lower()
    return s.map({yes.lower(): 1.0, no.lower(): 0.0})


def clinical_table(path):
    c = pd.read_csv(path)
    ct = pd.to_datetime(c["ct_date"], errors="coerce", format="%m/%d/%Y")
    last = pd.to_datetime(c["date_of_last_known_alive"], errors="coerce", format="%m/%d/%Y")
    death = pd.to_datetime(c["date_of_death"], errors="coerce", format="%m/%d/%Y")
    dead = c["survival_status"].astype(str).str.lower().eq("dead")
    end = death.where(dead & death.notna(), last)
    rec = pd.to_datetime(c["date_of_recurrence"], errors="coerce", format="%m/%d/%Y")
    is_rec = c["recurrence"].astype(str).str.lower().eq("yes") & rec.notna()
    rfs_end = rec.where(is_rec, end)  # recurrence-free survival: recurrence or death, whichever first
    out = pd.DataFrame({
        "PatientID": c["case_id"].astype(str),
        "time_days": (end - ct).dt.days,
        "event": dead.astype(int),
        "rfs_time": (rfs_end - ct).dt.days,
        "rfs_event": (is_rec | dead).astype(int),
        "egfr": c["egfr_mutation_status"].map(mut),
        "kras": c["kras_mutation_status"].map(mut),
        "recurrence": c["recurrence"].astype(str).str.lower().map({"yes": 1.0, "no": 0.0}),
        "age": pd.to_numeric(c["age_at_histological_diagnosis"], errors="coerce"),
        "male": c["gender"].astype(str).str.lower().eq("male").astype(float),
        "t_stage": c["pathological_t_stage"].map(lambda s: map_stage(s, "T")),
        "n_stage": c["pathological_n_stage"].map(lambda s: map_stage(s, "N")),
        "adeno": c["histology"].astype(str).str.lower().str.contains("adeno").astype(float),
        "smoker": c["smoking_status"].astype(str).str.lower().map(
            {"current": 1.0, "former": 1.0, "nonsmoker": 0.0}),
        "pack_years": pd.to_numeric(c["pack_years"], errors="coerce"),
        # pathology (known at surgery, before any outcome)
        "grade": c["histopathological_grade"].map(GRADE),
        "lvi": yes_no(c["lymphovascular_invasion"], "Present", "Absent"),
        "pleural": yes_no(c["pleural_invasion_elastic_visceral_or_parietal"], "Yes", "No"),
        "gg_pct": c["gg"].map(GG),
        "m_stage": c["pathological_m_stage"].astype(str).map(
            lambda x: 1.0 if x.upper().startswith("M1") else 0.0 if x.upper().startswith("M0") else np.nan),
        "path_missing": c["pathological_t_stage"].astype(str).str.lower().str.contains("not collected").astype(float),
        # treatment decided after surgery: sensitivity analysis only
        "adjuvant": yes_no(c["adjuvant_treatment"], "Yes", "No"),
    })
    out = out[out["time_days"] > 0].set_index("PatientID")
    return out


def prune_correlated(mu, icc, thr=0.90):
    """Greedy de-duplication: walk features from most to least robust (ICC) and drop any feature
    with |Spearman r| > thr to one already kept. Unsupervised (no outcome used)."""
    order = icc.reindex(mu.columns).fillna(0).sort_values(ascending=False).index
    r = mu[order].rank().corr().abs().values
    keep = []
    for i in range(len(order)):
        if all(r[i, j] <= thr for j in keep):
            keep.append(i)
    return list(order[keep])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "cohorts", "D1"))
    ap.add_argument("--corr", type=float, default=0.90)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    feat = os.path.join(a.root, "features")
    lines = []

    clin = clinical_table(os.path.join(a.root, "raw", "omics",
                                       "clinical_nsclc_radiogenomics__nsclc_radiogenomics_clinical.csv"))
    clin.to_csv(os.path.join(a.out, "clinical.csv"))
    lines.append(f"clinical: {len(clin)} patients, {int(clin.event.sum())} deaths, "
                 f"{int(clin.rfs_event.sum())} recurrence-or-death (RFS) events, "
                 f"median follow-up {clin.time_days.median():.0f} d")
    for g in ("egfr", "kras"):
        lines.append(f"  {g}: {int((clin[g] == 1).sum())} mutant / {int((clin[g] == 0).sum())} wildtype / "
                     f"{int(clin[g].isna().sum())} unknown")

    srcs = {"ct": "d1_ct_v2", "pet": "d1_pet_v2"}
    if os.path.exists(os.path.join(feat, "d1_fmcib_mu.parquet")):
        srcs["deep"] = "d1_fmcib"  # FMCIB foundation-model features (frozen encoder)
    for mod, stem in srcs.items():
        mu = pd.read_parquet(os.path.join(feat, f"{stem}_mu.parquet"))
        sd = pd.read_parquet(os.path.join(feat, f"{stem}_sigma.parquet"))
        icc = pd.read_csv(os.path.join(feat, f"{stem}_icc.csv"), index_col=0)["icc"]
        mu.index, sd.index = mu.index.astype(str), sd.index.astype(str)
        mu = mu.replace([np.inf, -np.inf], np.nan)
        mu = mu.loc[:, mu.notna().all() & (mu.std() > 0)]
        keep = prune_correlated(mu, icc, a.corr)
        mu, sd = mu[keep], sd.reindex(columns=keep).fillna(0)
        mu.to_parquet(os.path.join(a.out, f"{mod}_mu.parquet"))
        sd.to_parquet(os.path.join(a.out, f"{mod}_sigma.parquet"))
        n_cl = len(set(mu.index) & set(clin.index))
        lines.append(f"{mod.upper()}: {mu.shape[0]} patients ({n_cl} with clinical), "
                     f"{len(icc)} features -> {int((icc >= 0.75).sum())} robust -> {len(keep)} after "
                     f"|r|>{a.corr} de-duplication")

    g = pd.read_csv(os.path.join(a.root, "raw", "omics", "GSE103584", "GSE103584_R01_NSCLC_RNAseq.txt.gz"),
                    sep="\t", index_col=0)
    g = g.apply(pd.to_numeric, errors="coerce")
    g = g.loc[g.notna().mean(axis=1) >= 0.5]
    g = np.log2(g.fillna(0).clip(lower=0) + 1).T
    g.index = g.index.astype(str)
    g = g.loc[:, ~g.columns.duplicated()]
    g.columns = g.columns.astype(str)
    g.to_parquet(os.path.join(a.out, "gene.parquet"))
    lines.append(f"RNA-seq: {g.shape[0]} patients, {g.shape[1]} genes (expressed in >=50 %), log2(FPKM+1)")

    ids = clin.index
    has = pd.DataFrame(index=ids)
    for mod in srcs:
        has[mod] = ids.isin(pd.read_parquet(os.path.join(a.out, f"{mod}_mu.parquet")).index)
    has["gene"] = ids.isin(g.index)
    combo = has.apply(lambda r: "+".join(k for k in ("ct", "pet", "gene") if r[k]) or "clinical only", axis=1)
    if "deep" in has:
        lines.append(f"FMCIB deep CT features available for {int(has['deep'].sum())} patients")
    lines.append("modality combinations (all patients also have clinical data):")
    lines += [f"  {k:16s} {v}" for k, v in combo.value_counts().items()]
    lines.append(f"deaths by combination: " + ", ".join(
        f"{k}={int(clin.loc[combo[combo == k].index, 'event'].sum())}" for k in combo.value_counts().index))
    txt = "\n".join(lines)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
