@echo off
title UG-MRF step 3: radiomic features with uncertainty
cd /d "D:\Lung Cancer\code"
set "NIFTI=D:\Lung Cancer\data\nifti\nsclc_radiogenomics"
set "FEAT=D:\Lung Cancer\data\features"
set "VENV=D:\Lung Cancer\venv39"
set "PY=python"

rem --- 1) existing Python 3.9 environment from an earlier run?
if exist "%VENV%\Scripts\python.exe" (
  set "PY=%VENV%\Scripts\python.exe"
  goto check
)
rem --- 2) does PyRadiomics already work / install on your Python?
python -c "import radiomics" 2>nul && goto run
echo Trying to install PyRadiomics on your Python...
python -m pip install --only-binary=:all: pyradiomics pywavelets >nul 2>&1
python -c "import radiomics" 2>nul && goto run
rem --- 3) build a Python 3.9 environment just for this step
py -3.9 --version >nul 2>&1 || goto need39
echo Creating a Python 3.9 environment in %VENV% (one time, ~2 minutes)...
py -3.9 -m venv "%VENV%"
set "PY=%VENV%\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip >nul
"%PY%" -m pip install "numpy<2" pandas pyarrow SimpleITK pywavelets pykwalify six scipy
"%PY%" -m pip install --only-binary=:all: pyradiomics

:check
"%PY%" -c "import radiomics; print('PyRadiomics', radiomics.__version__)" || goto need39

:run
echo.
echo === CT features (10 perturbations per patient) ===
"%PY%" -u features\radiomics_uncertainty.py --nifti "%NIFTI%" --modality ct --n-perturb 10 --out "%FEAT%\d1_ct.parquet"
echo.
echo === PET features (10 perturbations per patient) ===
"%PY%" -u features\radiomics_uncertainty.py --nifti "%NIFTI%" --modality pet --n-perturb 10 --out "%FEAT%\d1_pet.parquet"
echo.
echo Features saved in %FEAT%
pause
goto :eof

:need39
echo.
echo PyRadiomics needs Python 3.9 on Windows (no ready-made installer for Python 3.12).
echo 1. Download "Windows installer (64-bit)" for Python 3.9.13:
echo      https://www.python.org/downloads/release/python-3913/
echo 2. Run it, tick "Install launcher for all users (py)". You do NOT need "Add to PATH".
echo 3. Double-click FEATURES.bat again. Your Python 3.12 stays as it is.
pause
