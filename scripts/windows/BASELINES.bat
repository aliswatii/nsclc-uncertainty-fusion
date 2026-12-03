@echo off
title UG-MRF baselines (Cox models + late fusion, same folds)
cd /d "D:\Lung Cancer\code"
set "D=D:\Lung Cancer\data"
python -u baselines.py --cohort "%D%\cohorts\D1" --out "%D%\runs\baselines" > "%D%\runs\baselines_log.txt" 2>&1
type "%D%\runs\baselines_log.txt"
pause
