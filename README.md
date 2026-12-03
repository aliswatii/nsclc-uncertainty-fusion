# Evaluating uncertainty-guided fusion for NSCLC survival prediction

Code for the paper **"Evaluating uncertainty-guided fusion: robust radiomic and foundation-model features for lung cancer survival prediction"**.

The pipeline extracts perturbation-robust CT and PET radiomics and frozen foundation-model (FMCIB) CT features, builds one tuned ridge-Cox expert per modality (CT, PET, FMCIB, RNA-seq, clinical), and compares twelve fusion strategies on identical cross-validation folds. Strategies range from equal-weight late fusion to learned weighting, stacking, cross-attention, tensor fusion and evidential (uncertainty-guided) fusion. The model is then validated externally on Lung1, and the two cohorts are pooled.

**Main finding.** Equal-weight late fusion of robust, nested-tuned experts gave the best concordance: overall-survival C-index 0.725 and recurrence-free-survival C-index 0.678 in NSCLC-Radiogenomics. Every learned or uncertainty-guided fusion rule did worse, and equal weighting stayed best when the two cohorts were pooled (633 patients, 436 deaths).

## Results at a glance

| Analysis | Model | C-index |
| --- | --- | --- |
| NSCLC-Radiogenomics, 5-fold CV x 3, OS | Late fusion, tuned experts (equal weights) | 0.725 ± 0.079 |
|  | Clinical Cox model | 0.692 ± 0.077 |
|  | Full evidential model (UG-MRF) | 0.647 ± 0.088 |
| External validation on Lung1, OS | Late fusion (clinical + CT + FMCIB) | 0.582 (95% CI 0.549–0.611) |
|  | Clinical | 0.561 (0.531–0.590) |
| Pooled cohorts, cohort-stratified, OS | Late fusion (equal weights) | 0.602 (0.586–0.619) |
|  | Cox stacking (learned weights) | 0.596 (0.581–0.614) |
|  | Clinical | 0.565 (0.548–0.583) |

The full text outputs of every analysis are in [`results/`](results/).

## Repository layout

```
build_cohort.py            model-ready NSCLC-Radiogenomics cohort (robust features, clinical, RNA-seq)
train.py                   full evidential model (UG-MRF) and its cross-validation
baselines.py               ridge Cox baselines per modality
fusion_benchmark.py        12 fusion strategies (late, stacking, cross-attention, tensor, evidential, ...)
fusion_v2.py               nested-tuned experts + equal / reliability / stacking fusion (main model)
clinical_utility.py        bootstrap CIs, Kaplan-Meier risk groups, time-dependent AUC  (Figure 4)
external_validation.py     train on NSCLC-Radiogenomics, test on Lung1               (Figure 6)
pooled_analysis.py         pooled cohorts, stratified Cox, learned vs equal fusion   (Figure 7)
eval_metrics.py            C-index, integrated Brier score, risk-coverage, AUC, ECE
make_figures.py            Figures 2-3 and the shared figure style
pipeline_figure.py         Figure 1 (study overview)
fig5_representative.py     Figure 5 (representative CT/PET patients)
supp_figures.py            Supplementary Figures S1-S3
data/                      download (IDC), DICOM -> NIfTI (CT, PET SUVbw, segmentations), QC
features/                  perturbation radiomics with ICC, FMCIB deep features
models/                    evidential survival heads and the UG-MRF network
tests/                     unit test of the fusion rule and metrics (no torch needed)
scripts/windows/           the double-click .bat launchers used to run every step on Windows
results/                   text summaries of all analyses reported in the paper
legacy/                    early scripts that are not used for the reported results
```

## Installation

Three Python environments are used, because PyRadiomics and FMCIB need older package versions.

| Environment | Python | Used for | Install |
| --- | --- | --- | --- |
| main | 3.10–3.12 | everything except the two feature extractors | `pip install -r requirements.txt` |
| radiomics | 3.9 | `features/radiomics_uncertainty.py` | `pip install -r requirements-radiomics.txt` |
| fmcib | 3.9 | `features/fmcib_features.py` | `pip install --prefer-binary --pre -r requirements-fmcib.txt` |

Check the core code with `python -I tests/test_core_numpy.py`.

## Data

All data are public. Nothing is redistributed in this repository.

| Cohort | Source | Use |
| --- | --- | --- |
| NSCLC-Radiogenomics (211 patients) | TCIA / NCI Imaging Data Commons; RNA-seq GEO GSE103584 | development (CT, PET, RNA-seq, clinical) |
| NSCLC-Radiomics, Lung1 (421 patients with CT) | TCIA / NCI Imaging Data Commons | external validation and pooled analysis |
| AIMI PET tumour annotations | NCI Imaging Data Commons | PET tumour masks |

Respect each collection's licence and cite the dataset DOIs.

## Reproducing the analysis

All scripts read and write one data folder. Set it once with an environment variable; otherwise the default `D:\Lung Cancer\data` is used. Figures are written to `UGMRF_FIGS`.

```bash
export UGMRF_DATA=/path/to/data          # Windows: set UGMRF_DATA=D:\path\to\data
export UGMRF_FIGS=/path/to/figures
```

| Step | Command (run from the repository root) | Windows launcher |
| --- | --- | --- |
| 1. Download images | `python data/download_small.py --out $UGMRF_DATA/raw_small --download` | `SMALL_DOWNLOAD.bat` |
| 2. Clinical data | `python data/download_clinical.py --out $UGMRF_DATA/raw/omics` | `GET_CLINICAL.bat` |
| 3. RNA-seq | `python data/download_omics.py --out $UGMRF_DATA/raw/omics --skip-tcga` | `GET_GENE_DATA.bat` |
| 4. DICOM to NIfTI | `python data/dicom_to_nifti.py --raw $UGMRF_DATA/raw_small --out $UGMRF_DATA/nifti --collection nsclc_radiogenomics` | `PREPROCESS.bat` |
| 5. Robust radiomics (radiomics env) | `python features/radiomics_uncertainty.py --nifti $UGMRF_DATA/nifti/nsclc_radiogenomics --modality ct --n-perturb 10 --out $UGMRF_DATA/features/d1_ct_v2.parquet` (repeat with `--modality pet` and `d1_pet_v2.parquet`) | `FEATURES_V2.bat` |
| 6. FMCIB features (fmcib env) | `python features/fmcib_features.py --stage seeds`, then `--stage extract`, then `--stage summary` | `FMCIB.bat` |
| 7. Cohort | `python build_cohort.py` | part of `FUSION.bat` and `RUN_V3.bat` |
| 8. Evidential model | `python train.py --cohort $UGMRF_DATA/cohorts/D1 --out $UGMRF_DATA/runs/ugmrf_v3_os --endpoint os` | `RUN_V3.bat` |
| 9. Fusion benchmark | `python fusion_benchmark.py --cohort $UGMRF_DATA/cohorts/D1 --out $UGMRF_DATA/runs/fusion_os --endpoint os` | `FUSION.bat` |
| 10. Main model | `python fusion_v2.py --cohort $UGMRF_DATA/cohorts/D1 --out $UGMRF_DATA/runs/fusion2_os --endpoint os` (and `rfs`) | `FUSION2.bat`, `PREDICTIONS.bat` |
| 11. Clinical utility | `python clinical_utility.py` | `FIG4.bat` |
| 12. Lung1 preprocessing | `download_small.py --lung1`, `dicom_to_nifti.py --collection nsclc_radiomics`, radiomics to `lung1_ct_v2.parquet`, `fmcib_features.py --prefix lung1 --nifti $UGMRF_DATA/nifti/nsclc_radiomics` | `LUNG1.bat` |
| 13. External validation | `python external_validation.py` | `EXTERNAL.bat` |
| 14. Pooled analysis | `python pooled_analysis.py` | `POOLED.bat` |
| 15. Figures | `pipeline_figure.py`, `make_figures.py`, `clinical_utility.py`, `supp_figures.py`, `fig5_representative.py` | `ALL_FIGURES.bat` |

Add `--smoke` to `train.py`, `fusion_benchmark.py` or `fusion_v2.py` for a quick test run. The Windows launchers assume the project folder `D:\Lung Cancer` with the code in `D:\Lung Cancer\code`; edit the paths at the top of each `.bat` file if yours differs.

## Citation

If you use this code, please cite the article (details in [`CITATION.cff`](CITATION.cff); to be updated on publication).

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). The imaging, clinical and genomic data remain under their original licences.
