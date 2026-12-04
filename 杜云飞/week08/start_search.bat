@echo off
cd /d "%~dp0"
"D:\Programs\Dev\Miniconda3\envs\py312\python.exe" "search\start.py"
if errorlevel 1 pause
exit /b 0
