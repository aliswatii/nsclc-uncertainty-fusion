@echo off
title UG-MRF: EXTERNAL VALIDATION on Lung1 (train NSCLC-Radiogenomics -> test Lung1)
cd /d "D:\Lung Cancer\code"
echo Training on NSCLC-Radiogenomics, testing on Lung1. About 3-10 minutes.
python -u external_validation.py > "D:\Lung Cancer\data\runs\external_lung1_log.txt" 2>&1
type "D:\Lung Cancer\data\runs\external_lung1_log.txt"
echo.
if not exist "D:\Lung Cancer\paper\figures\Fig6_external_validation.png" ( echo SOMETHING FAILED - tell Claude & pause & goto :eof )
echo DONE - copy everything above and send it to Claude.
pause
