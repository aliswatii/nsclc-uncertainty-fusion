@echo off
title UG-MRF gene expression download (GEO)
cd /d "D:\Lung Cancer\code"
python -m pip install --upgrade truststore
python -u data\download_omics.py --out "D:\Lung Cancer\data\raw\omics" --skip-tcga
echo.
dir /s /b "D:\Lung Cancer\data\raw\omics"
pause
