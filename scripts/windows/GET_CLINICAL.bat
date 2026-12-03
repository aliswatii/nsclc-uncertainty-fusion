@echo off
title UG-MRF: clinical tables from IDC
cd /d "D:\Lung Cancer\code"
python -m pip install --upgrade idc-index >nul
python -u data\download_clinical.py --out "D:\Lung Cancer\data\raw\omics" > "D:\Lung Cancer\data\raw\omics\clinical_log.txt" 2>&1
type "D:\Lung Cancer\data\raw\omics\clinical_log.txt"
pause
