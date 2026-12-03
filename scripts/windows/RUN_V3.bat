@echo off
title UG-MRF v3: ensembles + trust discounting, OS and RFS, with baselines
cd /d "D:\Lung Cancer\code"
set "D=D:\Lung Cancer\data"
set "R=%D%\runs"
echo === 1) Rebuild patient table (adds recurrence-free survival) ===
python -u build_cohort.py > "%R%\cohort_log.txt" 2>&1 || (type "%R%\cohort_log.txt" & goto fail)
findstr /c:"clinical:" "%R%\cohort_log.txt"

echo === 2) Smoke test ===
python -u train.py --cohort "%D%\cohorts\D1" --out "%R%\smoke" --smoke > "%R%\smoke_log.txt" 2>&1 || (type "%R%\smoke_log.txt" & goto fail)
echo smoke test OK

for %%E in (os rfs) do (
  echo.
  echo === Baselines, endpoint %%E ===
  python -u baselines.py --cohort "%D%\cohorts\D1" --out "%R%\baselines_%%E" --endpoint %%E > "%R%\baselines_%%E_log.txt" 2>&1
  echo === UG-MRF v3, endpoint %%E  [progress: %R%\v3_%%E_log.txt] ===
  python -u train.py --cohort "%D%\cohorts\D1" --out "%R%\ugmrf_v3_%%E" --endpoint %%E > "%R%\v3_%%E_log.txt" 2>&1
)
echo.
echo DONE - tell Claude; all results are in %R%
pause
goto :eof
:fail
echo Something failed - tell Claude; logs are in %R%
pause
