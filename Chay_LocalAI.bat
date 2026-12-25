@echo off
chcp 65001 >nul
title LocalAI (Dong cua so nay se tat toan bo chay ngam)
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "D:\LocalAI\scripts\launch_all.ps1"
if errorlevel 1 (
    echo.
    echo [LOI] Khoi chay that bai - ma loi: %ERRORLEVEL%
    pause
)
