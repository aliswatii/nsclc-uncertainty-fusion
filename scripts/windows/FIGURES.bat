@echo off
title UG-MRF: publication figures 1-4 (Times New Roman, Nature Communications style)
cd /d "D:\Lung Cancer\code"
python -c "import matplotlib" 2>nul || python -m pip install matplotlib
python -u pipeline_figure.py
python -u make_figures.py
if exist "D:\Lung Cancer\data\runs\fusion2_os\predictions.csv" python -u clinical_utility.py
echo.
echo Figures 1-4 (PDF vector, 600-dpi TIFF, PNG) are in D:\Lung Cancer\paper\figures
pause
