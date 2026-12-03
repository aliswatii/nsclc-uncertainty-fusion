@echo off
title UG-MRF: redraw Figure 4 only (uses saved predictions)
cd /d "D:\Lung Cancer\code"
python -u clinical_utility.py
echo.
echo DONE - tell Claude.
pause
