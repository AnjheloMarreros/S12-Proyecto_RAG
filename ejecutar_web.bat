@echo off
REM Ejecuta la interfaz web SIN compilar (modo desarrollo)
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if not exist .env (
  echo [Aviso] No existe el archivo .env. Copie .env.example como .env y ponga su GOOGLE_API_KEY.
)
python -m pip install -q -r requirements.txt || goto :error
python iniciar.py
pause
exit /b 0

:error
echo.
echo [ERROR] No se pudieron instalar las dependencias. Revise los mensajes de arriba.
pause
exit /b 1
