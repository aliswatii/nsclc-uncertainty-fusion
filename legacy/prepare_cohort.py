"""
Build a model-ready cohort folder from downloaded tables.

    <cohort>/clinical.csv   PatientID, time_days, event, egfr, kras, age, male, stage, adeno, smoker
    <cohort>/ct_mu.parquet  ct_sigma.parquet  pet_mu.parquet  pet_sigma.parquet   (optional)
    <cohort>/gene.parquet   patients x genes, log2(x+1)                          (optional)

    python prepare_cohort.py radiogenomics --clinical clinical_nsclc_radiogenomics.csv \
        --rnaseq omics/GSE103584/GSE103584_R01_NSCLC_RNAseq.txt.gz \
        --ct feats_ct --pet feats_pet --out cohorts/D1
    python prepare_cohort.py lung1 --clinical clinical_lung1.csv --ct feats_lung1_ct --out cohorts/D2
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd


def col(df, *cands):
    low = {c.lower().strip(): c for c in df.columns}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    for c in cands:  # substring fallback
        for k, v in low.items():
            if c.lower() in k:
                return v
    raise KeyError(f"none of {cands} in columns")


def mut(x):
    s = str(x).lower()
    return 1.0 if "mutant" in s else 0.0 if "wild" in s else np.nan


def stage_num(x):
    s = str(x).upper().replace("STAGE", "").strip()
    for r, v in (("IV", 4), ("III", 3), ("II", 2), ("I", 1)):
        if s.startswith(r):
            return v
    for ch in s:
        if ch.isdigit():
            return int(ch)
    return np.nan


def radiogenomics(df):
    pid = col(df, "Case ID")
    ct_date = pd.to_datetime(df[col(df, "CT Date")], errors="coerce")
    death = pd.to_datetime(df[col(df, "Date of Death")], errors="coerce")
    last = pd.to_datetime(df[col(df, "Date of Last Known Alive")], errors="coerce")
    dead = df[col(df, "Survival Status")].astype(str).str.lower().str.startswith("dead")
    end = np.where(dead & death.notna(), death, last)
    t = (pd.to_datetime(end) - ct_date).dt.days
    T = df[col(df, "Pathological T stage")].astype(str)
    N = df[col(df, "Pathological N stage")].astype(str)
    return pd.DataFrame({
        "PatientID": df[pid].astype(str),
        "time_days": t, "event": dead.astype(int),
        "egfr": df[col(df, "EGFR mutation status")].map(mut),
        "kras": df[col(df, "KRAS mutation status")].map(mut),
        "age": pd.to_numeric(df[col(df, "Age at Histological Diagnosis")], errors="coerce"),
        "male": df[col(df, "Gender")].astype(str).str.lower().str.startswith("m").astype(float),
        "t_stage": T.str.extract(r"(\d)")[0].astype(float),
        "n_stage": N.str.extract(r"(\d)")[0].astype(float),
        "adeno": df[col(df, "Histology")].astype(str).str.lower().str.contains("adeno").astype(float),
        "smoker": (~df[col(df, "Smoking status")].astype(str).str.lower().str.contains("never")).astype(float),
    })


def lung1(df):
    return pd.DataFrame({
        "PatientID": df[col(df, "PatientID")].astype(str),
        "time_days": pd.to_numeric(df[col(df, "Survival.time")], errors="coerce"),
        "event": pd.to_numeric(df[col(df, "deadstatus.event")], errors="coerce"),
        "egfr": np.nan, "kras": np.nan,
        "age": pd.to_numeric(df[col(df, "age")], errors="coerce"),
        "male": df[col(df, "gender")].astype(str).str.lower().str.startswith("m").astype(float),
        "t_stage": pd.to_numeric(df[col(df, "clinical.T.Stage")], errors="coerce"),
        "n_stage": pd.to_numeric(df[col(df, "Clinical.N.Stage")], errors="coerce"),
        "adeno": df[col(df, "Histology")].astype(str).str.lower().str.contains("adeno").astype(float),
        "smoker": np.nan,
    })


def load_rnaseq(path):
    g = pd.read_csv(path, sep="\t", index_col=0)
    g = g.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    g = g.T  # patients x genes
    g.index = g.index.astype(str)
    if g.max().max() > 50:  # raw / FPKM-like scale -> log
        g = np.log2(g.clip(lower=0) + 1)
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["radiogenomics", "lung1"])
    ap.add_argument("--clinical", required=True)
    ap.add_argument("--rnaseq")
    ap.add_argument("--ct", help="stem passed to radiomics_uncertainty.py --out (without .parquet)")
    ap.add_argument("--pet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    raw = pd.read_csv(a.clinical) if a.clinical.endswith(".csv") else pd.read_excel(a.clinical)
    clin = radiogenomics(raw) if a.kind == "radiogenomics" else lung1(raw)
    clin = clin.dropna(subset=["time_days", "event"])
    clin = clin[clin.time_days > 0]
    clin.to_csv(os.path.join(a.out, "clinical.csv"), index=False)
    for name, stem in (("ct", a.ct), ("pet", a.pet)):
        if stem:
            shutil.copy(stem + "_mu.parquet", os.path.join(a.out, f"{name}_mu.parquet"))
            shutil.copy(stem + "_sigma.parquet", os.path.join(a.out, f"{name}_sigma.parquet"))
    if a.rnaseq:
        load_rnaseq(a.rnaseq).to_parquet(os.path.join(a.out, "gene.parquet"))
    print(clin.describe(include="all").T[["count"]].T)
