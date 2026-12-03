@echo off
title UG-MRF SMALL dataset download (~32 GB)
cd /d "D:\Lung Cancer\code"
python -m pip install --upgrade idc-index truststore >nul
echo Core only = 22.2 GB    Core + extras = 32.3 GB
set /p ANS=Download [C]ore only, core+[E]xtras, or [N]othing? 
if /i "%ANS%"=="C" python -u data\download_small.py --out "D:\Lung Cancer\data\raw_small" --download
if /i "%ANS%"=="E" python -u data\download_small.py --out "D:\Lung Cancer\data\raw_small" --download --extras
echo.
echo Re-run this file to resume; finished files are skipped.
pause
