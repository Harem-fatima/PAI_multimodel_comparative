@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (py run_website.py) else (python run_website.py)
pause
