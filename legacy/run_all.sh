#!/usr/bin/env bash
# End-to-end pipeline. Edit ROOT, then:  bash run_all.sh
# Note: pyradiomics wheels lag new Pythons; use Python 3.10/3.11 (conda create -n ugmrf python=3.11).
set -euo pipefail
ROOT=${ROOT:-$HOME/lung_ugmrf_data}
RAW=$ROOT/raw; NII=$ROOT/nifti; FEAT=$ROOT/features; COH=$ROOT/cohorts; RUNS=$ROOT/runs
mkdir -p "$RAW" "$NII" "$FEAT" "$COH" "$RUNS"

# 1) download (check sizes first with --dry-run)
python data/download_imaging.py --out "$RAW" --collections core --dry-run
python data/download_imaging.py --out "$RAW" --collections core
python data/download_imaging.py --out "$RAW" --collections uncertainty
python data/download_omics.py   --out "$RAW/omics" --skip-tcga
echo ">> Now save the TCIA clinical CSVs by hand into $RAW/omics (see data/download_omics.py header)"

# 2) DICOM -> NIfTI
for C in nsclc_radiogenomics nsclc_radiomics rider_lung_ct; do
  python data/dicom_to_nifti.py --raw "$RAW" --out "$NII" --collection $C | tee "$NII/$C.log"
done

# 3) perturbation radiomics (feature-level uncertainty)
python features/radiomics_uncertainty.py --nifti "$NII/nsclc_radiogenomics" --modality ct  --out "$FEAT/d1_ct.parquet"
python features/radiomics_uncertainty.py --nifti "$NII/nsclc_radiogenomics" --modality pet --out "$FEAT/d1_pet.parquet"
python features/radiomics_uncertainty.py --nifti "$NII/nsclc_radiomics"     --modality ct  --out "$FEAT/lung1_ct.parquet"

# 4) cohorts
RNA=$(ls "$RAW"/omics/GSE103584/*RNAseq*.txt.gz | head -1)
python prepare_cohort.py radiogenomics --clinical "$RAW/omics/clinical_nsclc_radiogenomics.csv" \
  --rnaseq "$RNA" --ct "$FEAT/d1_ct" --pet "$FEAT/d1_pet" --out "$COH/D1"
python prepare_cohort.py lung1 --clinical "$RAW/omics/clinical_lung1.csv" --ct "$FEAT/lung1_ct" --out "$COH/D2"

# 5) experiments
python train.py --cohort "$COH/D1" --out "$RUNS/d1_full"
python train.py --cohort "$COH/D1" --out "$RUNS/d1_meanfuse"  --fusion mean
python train.py --cohort "$COH/D1" --out "$RUNS/d1_nofeatunc" --no-feature-unc
python train.py --cohort "$COH/D1" --out "$RUNS/d1_noalign"   --no-align
python train.py --cohort "$COH/D1" --out "$RUNS/d1_nokl"      --kl 0
python train.py --cohort "$COH/D1" --external "$COH/D2" --out "$RUNS/d1_to_lung1"

# 6) radiogenomic associations (needs MSigDB Hallmark GMT)
# python radiogenomics.py --cohort "$COH/D1" --pred "$RUNS/d1_full/cv_predictions.csv" \
#   --gmt h.all.v2024.1.Hs.symbols.gmt --out "$RUNS/d1_full/radiogenomics"
