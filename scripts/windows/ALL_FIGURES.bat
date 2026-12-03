@echo off
title UG-MRF: redraw ALL paper figures without in-figure titles (Fig 1-5, S1-S3)
cd /d "D:\Lung Cancer\code"
set "L=D:\Lung Cancer\data\runs\all_figures_log.txt"
echo Redrawing all figures at LOW priority (Lung1 keeps running). About 5 minutes.
echo [1/5] Figure 1 ... & start "" /low /wait /b python -u pipeline_figure.py > "%L%" 2>&1
echo [2/5] Figures 2-3 ... & start "" /low /wait /b python -u make_figures.py >> "%L%" 2>&1
echo [3/5] Figure 4 ... & start "" /low /wait /b python -u clinical_utility.py >> "%L%" 2>&1
echo [4/5] Supplementary S1-S3 ... & start "" /low /wait /b python -u supp_figures.py >> "%L%" 2>&1
echo [5/5] Figure 5 ... & start "" /low /wait /b python -u fig5_representative.py >> "%L%" 2>&1
findstr /i "error traceback" "%L%" && echo SOMETHING FAILED - tell Claude
echo.
echo DONE - tell Claude.
pause
