@echo off
title UG-MRF: pathology variables in the clinical expert
cd /d "D:\Lung Cancer\code"
set "D=D:\Lung Cancer\data"
set "R=%D%\runs"
echo === Rebuilding patient table (adds grade, invasion, ground-glass %%, M stage, adjuvant) ===
python -u build_cohort.py > "%R%\cohort_log.txt" 2>&1 || (type "%R%\cohort_log.txt" & goto fail)
python -u fusion_v2.py --cohort "%D%\cohorts\D1" --out "%R%\fusion2_path_smoke" --smoke --clin-set pathology > "%R%\fusion2_path_smoke_log.txt" 2>&1 || (type "%R%\fusion2_path_smoke_log.txt" & goto fail)
echo smoke test OK
for %%S in (pathology pathology_adjuvant) do (
  for %%E in (os rfs) do (
    echo === clinical set %%S, endpoint %%E ===
    python -u fusion_v2.py --cohort "%D%\cohorts\D1" --out "%R%\fusion2_%%S_%%E" --endpoint %%E --clin-set %%S > "%R%\fusion2_%%S_%%E_log.txt" 2>&1
    powershell -NoProfile -Command "Get-Content -TotalCount 9 -LiteralPath '%R%\fusion2_%%S_%%E\summary.txt'"
  )
)
echo.
echo DONE - tell Claude.
pause
goto :eof
:fail
echo Something failed - tell Claude; logs are in %R%
pause
