@echo off
title UG-MRF: Figure 5 - representative patients (CT / PET images)
cd /d "D:\Lung Cancer\code"
if not exist "D:\Lung Cancer\data\runs\fusion2_os\predictions.csv" ( echo Run PREDICTIONS.bat first & pause & goto :eof )
start "" /low /wait /b python -u fig5_representative.py > "D:\Lung Cancer\data\runs\fig5_log.txt" 2>&1
type "D:\Lung Cancer\data\runs\fig5_log.txt"
echo.
echo DONE - Figure 5 is in D:\Lung Cancer\paper\figures. Tell Claude.
pause
