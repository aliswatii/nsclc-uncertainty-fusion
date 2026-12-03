@echo off
title UG-MRF: figures for manuscript version 1 (Figure 5 + supplementary S1-S3)
cd /d "D:\Lung Cancer\code"
echo [1/2] Supplementary figures S1-S3 ...
start "" /low /wait /b python -u supp_figures.py > "D:\Lung Cancer\data\runs\supp_figures_log.txt" 2>&1
echo [2/2] Figure 5 - representative patients (CT / PET images) ...
start "" /low /wait /b python -u fig5_representative.py > "D:\Lung Cancer\data\runs\fig5_log.txt" 2>&1
type "D:\Lung Cancer\data\runs\fig5_log.txt"
echo.
echo DONE - tell Claude.
pause
