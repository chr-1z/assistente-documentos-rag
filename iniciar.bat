@echo off
cd /d "%~dp0"
title Assistente de Documentos
if exist ".venv\Scripts\python.exe" goto run
echo Rode o instalar.bat primeiro.
pause
exit /b 1
:run
echo Abrindo http://127.0.0.1:8000 no navegador. Para encerrar, feche esta janela.
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 60;$i++){try{$null=Invoke-WebRequest http://127.0.0.1:8000/api/documents -UseBasicParsing -TimeoutSec 2;Start-Process http://127.0.0.1:8000;break}catch{Start-Sleep 1}}"
".venv\Scripts\python.exe" -m doc_assistant serve
pause
