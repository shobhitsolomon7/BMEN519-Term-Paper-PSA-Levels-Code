@echo off
rem Double-click to run the whole job. The window stays open at the end so you can read the result.
cd /d "%~dp0"
where python >nul 2>nul
if %errorlevel%==0 (python run_everything.py %*) else (py run_everything.py %*)
echo.
pause
