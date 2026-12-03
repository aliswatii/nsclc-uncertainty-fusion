@echo off
title UG-MRF fusion benchmark (UG-EF vs late fusion, stacking, cross-attention, tensor fusion)
cd /d "D:\Lung Cancer\code"
set "D=D:\Lung Cancer\data"
set "R=%D%\runs"
echo === Rebuilding patient table (adds FMCIB deep features if extracted) ===
python -u build_cohort.py > "%R%\cohort_log.txt" 2>&1 || (type "%R%\cohort_log.txt" & goto fail)
type "%R%\cohort_log.txt" | findstr /c:"CT:" /c:"PET:" /c:"DEEP:" /c:"FMCIB"
echo === Smoke test ===
python -u fusion_benchmark.py --cohort "%D%\cohorts\D1" --out "%R%\fusion_smoke" --smoke > "%R%\fusion_smoke_log.txt" 2>&1 || (type "%R%\fusion_smoke_log.txt" & goto fail)
echo smoke test OK
for %%E in (os rfs) do (
  echo === Fusion benchmark, endpoint %%E  [progress: %R%\fusion_%%E_log.txt] ===
  python -u fusion_benchmark.py --cohort "%D%\cohorts\D1" --out "%R%\fusion_%%E" --endpoint %%E > "%R%\fusion_%%E_log.txt" 2>&1
  type "%R%\fusion_%%E\summary.txt"
)
echo.
echo DONE - tell Claude.
pause
goto :eof
:fail
echo Something failed - tell Claude; logs are in %R%
pause
