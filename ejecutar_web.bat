@echo off
REM Ejecuta la interfaz web SIN compilar (modo desarrollo)
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python -m pip install -q flask waitress
python iniciar.py
pause
