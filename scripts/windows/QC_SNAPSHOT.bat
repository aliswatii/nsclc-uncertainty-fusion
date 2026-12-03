@echo off
title UG-MRF QC snapshots
cd /d "D:\Lung Cancer\code"
python -m pip install --upgrade matplotlib >nul
if not exist "D:\Lung Cancer\data\qc_png" mkdir "D:\Lung Cancer\data\qc_png"
python -u data\qc_snapshot.py R01-001 R01-002 R01-003 R01-004 AMC-012 > "D:\Lung Cancer\data\qc_png\qc.txt" 2>&1
type "D:\Lung Cancer\data\qc_png\qc.txt"
pause
