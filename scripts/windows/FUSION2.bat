@echo off
title UG-MRF fusion v2: tuned experts + learned fusion vs tuned late fusion
cd /d "D:\Lung Cancer\code"
set "D=D:\Lung Cancer\data"
set "R=%D%\runs"
python -u fusion_v2.py --cohort "%D%\cohorts\D1" --out "%R%\fusion2_smoke" --smoke > "%R%\fusion2_smoke_log.txt" 2>&1 || (type "%R%\fusion2_smoke_log.txt" & goto fail)
echo smoke test OK
for %%E in (os rfs) do (
  echo === endpoint %%E  [progress: %R%\fusion2_%%E_log.txt] ===
  python -u fusion_v2.py --cohort "%D%\cohorts\D1" --out "%R%\fusion2_%%E" --endpoint %%E > "%R%\fusion2_%%E_log.txt" 2>&1
  type "%R%\fusion2_%%E\summary.txt"
)
echo.
echo DONE - tell Claude.
pause
goto :eof
:fail
echo Something failed - tell Claude; logs are in %R%
pause
