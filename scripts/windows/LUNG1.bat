@echo off
title UG-MRF Lung1: download + convert + CT radiomics + FMCIB (several hours, unattended)
cd /d "D:\Lung Cancer\code"
set "D=D:\Lung Cancer\data"
set "R=%D%\runs"
set "PY39=D:\Lung Cancer\venv39\Scripts\python.exe"
set "PYF=D:\Lung Cancer\venv_fmcib39\Scripts\python.exe"
if not exist "%R%" mkdir "%R%"
echo Progress logs: %R%\lung1_*.txt   - you can leave this running.

echo [1/4] Downloading Lung1 (CT + expert tumour outlines) ...
python -u data\download_small.py --out "%D%\raw_small" --lung1 --download > "%R%\lung1_1_download.txt" 2>&1
findstr /c:"note:" /c:"nsclc_radiomics" /c:"TOTAL" "%R%\lung1_1_download.txt"

echo [2/4] Converting to NIfTI + QC ...
python -u data\dicom_to_nifti.py --raw "%D%\raw_small" --out "%D%\nifti" --collection nsclc_radiomics > "%R%\lung1_2_nifti.txt" 2>&1 || goto fail
powershell -NoProfile -Command "Get-Content -Tail 8 -LiteralPath '%R%\lung1_2_nifti.txt'"

echo [3/4] CT radiomics with perturbation uncertainty (longest step, ~2-3 h) ...
"%PY39%" -X faulthandler -u features\radiomics_uncertainty.py --nifti "%D%\nifti\nsclc_radiomics" --modality ct --n-perturb 10 --jobs 2 --out "%D%\features\lung1_ct_v2.parquet" > "%R%\lung1_3_radiomics.txt" 2>&1 || goto fail
powershell -NoProfile -Command "Get-Content -Tail 12 -LiteralPath '%R%\lung1_3_radiomics.txt'"

echo [4/4] FMCIB deep features ...
"%PYF%" -u features\fmcib_features.py --stage seeds --nifti "%D%\nifti\nsclc_radiomics" --prefix lung1 > "%R%\lung1_4_fmcib.txt" 2>&1 || goto fail
"%PYF%" -X faulthandler -u features\fmcib_features.py --stage extract --prefix lung1 >> "%R%\lung1_4_fmcib.txt" 2>&1 || goto fail
"%PYF%" -u features\fmcib_features.py --stage summary --prefix lung1 >> "%R%\lung1_4_fmcib.txt" 2>&1 || goto fail
powershell -NoProfile -Command "Get-Content -Tail 3 -LiteralPath '%R%\lung1_4_fmcib.txt'"
echo.
echo DONE - tell Claude.
pause
goto :eof
:fail
echo A step failed - tell Claude; logs are %R%\lung1_*.txt
pause
