@echo off
title UG-MRF diagnostic
cd /d "D:\Lung Cancer\code"
python -u data\diagnose.py AMC-012 R01-001 R01-002 > "D:\Lung Cancer\data\diagnose.txt" 2>&1
type "D:\Lung Cancer\data\diagnose.txt"
echo.
echo Saved to D:\Lung Cancer\data\diagnose.txt
pause
