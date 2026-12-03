@echo off
title UG-MRF step 3: radiomic features v2 (volume-adaptation perturbations)
cd /d "D:\Lung Cancer\code"
set "PY=D:\Lung Cancer\venv39\Scripts\python.exe"
set "NIFTI=D:\Lung Cancer\data\nifti\nsclc_radiogenomics"
set "FEAT=D:\Lung Cancer\data\features"
echo CT then PET, 10 perturbations each. Progress: %FEAT%\ct_v2_log.txt and pet_v2_log.txt
"%PY%" -X faulthandler -u features\radiomics_uncertainty.py --nifti "%NIFTI%" --modality ct --n-perturb 10 --jobs 2 --out "%FEAT%\d1_ct_v2.parquet" > "%FEAT%\ct_v2_log.txt" 2>&1
"%PY%" -X faulthandler -u features\radiomics_uncertainty.py --nifti "%NIFTI%" --modality pet --n-perturb 10 --jobs 2 --out "%FEAT%\d1_pet_v2.parquet" > "%FEAT%\pet_v2_log.txt" 2>&1
type "%FEAT%\ct_v2_log.txt" | findstr /v /c:"ok ("
type "%FEAT%\pet_v2_log.txt" | findstr /v /c:"ok ("
echo.
echo DONE. Features in %FEAT%  (files *_v2*)
pause
