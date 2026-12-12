@echo off
REM ============================================================
REM  Genera el ejecutable: dist\AsistenteRAG\AsistenteRAG.exe
REM ============================================================
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat (call .venv\Scripts\activate.bat) else (echo [Aviso] No se encontro .venv, se usara el Python del sistema.)

echo.
echo [1/4] Instalando dependencias...
python -m pip install -q -r requirements.txt || goto :error

echo [2/4] Compilando con PyInstaller (puede tardar 5-15 minutos)...
pyinstaller AsistenteRAG.spec --noconfirm --clean || goto :error

echo [3/4] Copiando base vectorial, documentos y .env...
xcopy /E /I /Y bd_vectorial dist\AsistenteRAG\bd_vectorial >nul
xcopy /E /I /Y datos dist\AsistenteRAG\datos >nul
if exist .env copy /Y .env dist\AsistenteRAG\.env >nul

echo [4/4] Guardando el modelo de embeddings junto al .exe (para no descargarlo en cada PC)...
python -c "from sentence_transformers import SentenceTransformer as S; S('paraphrase-multilingual-MiniLM-L12-v2').save(r'dist\AsistenteRAG\paraphrase-multilingual-MiniLM-L12-v2')"

echo.
echo ============================================================
echo  LISTO: dist\AsistenteRAG\AsistenteRAG.exe
echo  Para compartirlo, comprima TODA la carpeta dist\AsistenteRAG
echo ============================================================
pause
exit /b 0

:error
echo.
echo [ERROR] La construccion fallo. Revise los mensajes de arriba.
pause
exit /b 1
