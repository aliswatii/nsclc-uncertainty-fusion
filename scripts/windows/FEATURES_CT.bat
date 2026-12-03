@echo off
title UG-MRF step 3b: CT radiomic features
cd /d "D:\Lung Cancer\code"
set "PY=D:\Lung Cancer\venv39\Scripts\python.exe"
set "LOG=D:\Lung Cancer\data\features\ct_log.txt"
del /q "D:\Lung Cancer\data\features\debug_ct*" 2>nul
echo CT features: 144 patients x 11 extractions. Progress is also written to %LOG%
"%PY%" -u features\radiomics_uncertainty.py --nifti "D:\Lung Cancer\data\nifti\nsclc_radiogenomics" --modality ct --n-perturb 10 --jobs 2 --out "D:\Lung Cancer\data\features\d1_ct.parquet" > "%LOG%" 2>&1
type "%LOG%"
pause
