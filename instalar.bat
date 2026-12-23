@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
title Instalar Assistente de Documentos

echo.
echo [1/5] Python
call :find_python
if defined PY goto python_ok
echo Python 3.11 a 3.13 nao encontrado. Instalando o 3.12...
winget install -e --id Python.Python.3.12 --source winget --scope user --accept-package-agreements --accept-source-agreements
call :find_python
if not defined PY goto fail_python
:python_ok
%PY% --version

echo.
echo [2/5] Tesseract (OCR)
call :find_tesseract
if defined TESS goto tess_ok
echo O Windows pode pedir sua autorizacao.
winget install -e --id UB-Mannheim.TesseractOCR --source winget --accept-package-agreements --accept-source-agreements
call :find_tesseract
if not defined TESS goto fail_tess
:tess_ok
echo %TESS%

echo.
echo [3/5] Bibliotecas do projeto (a primeira vez demora alguns minutos)
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
if errorlevel 1 goto fail_pip
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -e ".[dev]"
if errorlevel 1 goto fail_pip

echo.
echo [4/5] Configuracao
if not exist ".env" copy /y ".env.example" ".env" >nul
findstr /b /c:"TESSDATA_PREFIX=" ".env" >nul && goto env_ok
>>".env" echo.
>>".env" echo TESSERACT_CMD=%TESS%
>>".env" echo TESSDATA_PREFIX=tessdata
:env_ok
findstr /r /c:"^GEMINI_API_KEY=[A-Za-z0-9]" ".env" >nul
if not errorlevel 1 goto key_ok
echo O Bloco de Notas vai abrir. Cole sua chave logo depois de GEMINI_API_KEY=
echo Salve com Ctrl+S e feche a janela para continuar.
echo Chave gratuita: https://aistudio.google.com
start "" /wait notepad.exe ".env"
:key_ok

echo.
echo [5/5] Conferindo tudo (baixa o modelo de embeddings na primeira vez)
".venv\Scripts\python.exe" -m doc_assistant check
if errorlevel 1 goto fail_check
echo.
echo Tudo pronto. Use o iniciar.bat para abrir o aplicativo.
pause
exit /b 0

:find_python
set "PY="
for %%V in (3.12 3.13 3.11) do if not defined PY py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
if defined PY exit /b 0
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
exit /b 0

:find_tesseract
set "TESS="
for %%P in ("%ProgramFiles%\Tesseract-OCR\tesseract.exe" "%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe") do if exist "%%~P" set "TESS=%%~P"
exit /b 0

:fail_python
echo [erro] Nao consegui instalar o Python. Baixe em https://www.python.org/downloads/ e rode de novo.
goto fail
:fail_tess
echo [erro] Nao consegui instalar o Tesseract.
echo Baixe em https://github.com/UB-Mannheim/tesseract/wiki e rode de novo.
goto fail
:fail_pip
echo [erro] Falha ao instalar as bibliotecas. Veja a mensagem acima.
goto fail
:fail_check
echo.
echo [atencao] Algum item acima falhou. Corrija e rode este arquivo de novo.
:fail
pause
exit /b 1
