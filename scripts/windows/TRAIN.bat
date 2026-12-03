@echo off
title UG-MRF step 4: patient table + training
cd /d "D:\Lung Cancer\code"
set "D=D:\Lung Cancer\data"
set "LOG=%D%\runs\train_log.txt"
if not exist "%D%\runs" mkdir "%D%\runs"
rem never upgrade an existing PyTorch (keeps the user's GPU build); install only what is missing
python -c "import torch" 2>nul || python -m pip install torch
python -c "import sklearn" 2>nul || python -m pip install scikit-learn
python -c "import pyarrow" 2>nul || python -m pip install pyarrow
python -c "import torch, sklearn; print('torch', torch.__version__, '| GPU:', torch.cuda.is_available(), '| sklearn', sklearn.__version__)"

echo.
echo === 1) Building the patient table ===
python -u build_cohort.py > "%D%\runs\cohort_log.txt" 2>&1
type "%D%\runs\cohort_log.txt"
if errorlevel 1 goto fail

echo.
echo === 2) Smoke test (1 minute) ===
python -u train.py --cohort "%D%\cohorts\D1" --out "%D%\runs\smoke" --smoke > "%D%\runs\smoke_log.txt" 2>&1
if errorlevel 1 (type "%D%\runs\smoke_log.txt" & goto fail)
echo smoke test OK

echo.
echo === 3) Full training: UG-MRF v2 (in-fold selection, early stopping, modality dropout), 5-fold x 3 repeats (progress in %LOG%) ===
python -u train.py --cohort "%D%\cohorts\D1" --out "%D%\runs\ugmrf_v2" > "%LOG%" 2>&1
type "%LOG%"
echo.
echo DONE. Results in %D%\runs\ugmrf_v2
pause
goto :eof

:fail
echo.
echo Something failed - tell Claude; the logs are in %D%\runs
pause
