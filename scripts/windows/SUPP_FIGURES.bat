@echo off
title UG-MRF: supplementary figures S1-S3 (feature selection, correlation, calibration)
cd /d "D:\Lung Cancer\code"
echo Runs at LOW priority so Lung1 keeps full speed. About 2-5 minutes.
start "" /low /wait /b python -u supp_figures.py > "D:\Lung Cancer\data\runs\supp_figures_log.txt" 2>&1
type "D:\Lung Cancer\data\runs\supp_figures_log.txt"
if not exist "D:\Lung Cancer\paper\figures\FigS3_calibration.png" goto fail
echo.
echo DONE - Figures S1-S3 are in D:\Lung Cancer\paper\figures. Tell Claude.
pause
goto :eof
:fail
echo Something failed - tell Claude; log: D:\Lung Cancer\data\runs\supp_figures_log.txt
pause
