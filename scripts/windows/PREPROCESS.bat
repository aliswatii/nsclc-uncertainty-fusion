@echo off
title UG-MRF step 2: DICOM to NIfTI + QC
cd /d "D:\Lung Cancer\code"
python -m pip install --upgrade SimpleITK pydicom numpy pandas scipy matplotlib pylibjpeg pylibjpeg-libjpeg >nul
set RAW=D:\Lung Cancer\data\raw_small
set OUT=D:\Lung Cancer\data\nifti
python -u data\dicom_to_nifti.py --raw "%RAW%" --out "%OUT%" --collection nsclc_radiogenomics
python -u data\qc_snapshot.py R01-001 R01-002 R01-003 R01-004 R01-005 AMC-012 > "D:\Lung Cancer\data\qc_png\qc.txt" 2>&1
echo.
echo QC table: %OUT%\nsclc_radiogenomics_qc.csv    pictures: D:\Lung Cancer\data\qc_png
pause
