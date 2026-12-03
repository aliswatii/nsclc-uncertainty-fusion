@echo off
title UG-MRF: deep CT features from the FMCIB foundation model
cd /d "D:\Lung Cancer\code"
rem FMCIB pins old packages (e.g. pandas 1.5.3) that only install on older Python -> use Python 3.9
set "VENV=D:\Lung Cancer\venv_fmcib39"
set "PY=%VENV%\Scripts\python.exe"
set "LOG=D:\Lung Cancer\data\features\fmcib_log.txt"
if not exist "%PY%" (
  py -3.9 --version >nul 2>&1 || (echo Python 3.9 launcher not found & goto fail)
  echo Creating a Python 3.9 environment for FMCIB in %VENV% ...
  py -3.9 -m venv "%VENV%"
)
"%PY%" -c "import fmcib" 2>nul || (
  echo Installing FMCIB into %VENV% - one time, 5-20 minutes depending on download speed...
  "%PY%" -m pip install --upgrade pip "setuptools<70" wheel
  "%PY%" -m pip install --prefer-binary --pre foundation-cancer-image-biomarker SimpleITK pyarrow
)
"%PY%" -c "import fmcib, torch; print('fmcib OK | torch', torch.__version__, '| GPU', torch.cuda.is_available())" || goto fail
echo Step 1: cutting 50 mm tumour patches; step 2: FMCIB encoder on CPU (roughly 20-60 minutes in total).
echo The window stays quiet; progress is written to %LOG%
rem three separate processes: SimpleITK (seeds) and ITK (FMCIB loader) must not share a process
"%PY%" -u features\fmcib_features.py --stage seeds > "%LOG%" 2>&1 || goto fail
"%PY%" -X faulthandler -u features\fmcib_features.py --stage extract >> "%LOG%" 2>&1 || goto showfail
"%PY%" -u features\fmcib_features.py --stage summary >> "%LOG%" 2>&1 || goto showfail
powershell -NoProfile -Command "Get-Content -Tail 12 -LiteralPath '%LOG%'"
echo.
echo DONE - tell Claude.
pause
goto :eof
:showfail
powershell -NoProfile -Command "Get-Content -Tail 25 -LiteralPath '%LOG%'"
echo FMCIB extraction failed - tell Claude; the log is %LOG%
pause
goto :eof
:fail
echo FMCIB could not be installed or imported - tell Claude (the messages above show why).
pause
