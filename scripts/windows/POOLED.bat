@echo off
title UG-MRF: POOLED ANALYSIS (NSCLC-Radiogenomics + Lung1, stratified Cox, learned vs equal fusion)
cd /d "D:\Lung Cancer\code"
echo Pooling both cohorts (about 630 patients). About 5-15 minutes.
python -u pooled_analysis.py > "D:\Lung Cancer\data\runs\pooled_log.txt" 2>&1
type "D:\Lung Cancer\data\runs\pooled_log.txt"
echo.
if not exist "D:\Lung Cancer\paper\figures\Fig7_pooled_analysis.png" ( echo SOMETHING FAILED - tell Claude & pause & goto :eof )
echo DONE - copy everything above and send it to Claude.
pause
