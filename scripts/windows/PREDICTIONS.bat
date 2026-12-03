@echo off
title UG-MRF: per-patient predictions, Kaplan-Meier, time-dependent AUC, bootstrap CIs (Figure 4)
cd /d "D:\Lung Cancer\code"
set "D=D:\Lung Cancer\data"
set "R=%D%\runs"
echo Runs at LOW priority so the Lung1 job keeps full speed. About 5-15 minutes.
for %%E in (os rfs) do (
  echo === fusion v2 with saved predictions, endpoint %%E  [log: %R%\fusion2_%%E_log.txt] ===
  start "" /low /wait /b python -u fusion_v2.py --cohort "%D%\cohorts\D1" --out "%R%\fusion2_%%E" --endpoint %%E > "%R%\fusion2_%%E_log.txt" 2>&1
  if not exist "%R%\fusion2_%%E\predictions.csv" ( type "%R%\fusion2_%%E_log.txt" & goto fail )
)
echo === clinical utility analysis + Figure 4 ===
start "" /low /wait /b python -u clinical_utility.py > "%R%\clinical_utility_log.txt" 2>&1
type "%R%\clinical_utility_log.txt"
if not exist "D:\Lung Cancer\paper\figures\Fig4_clinical_utility.png" goto fail
echo.
echo DONE - Figure 4 is in D:\Lung Cancer\paper\figures. Tell Claude.
pause
goto :eof
:fail
echo Something failed - tell Claude; logs are in %R%
pause
