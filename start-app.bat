@echo off
setlocal EnableExtensions DisableDelayedExpansion
call "%~dp0windows-env.cmd" || goto :fail
cd /d "%~dp0backend" || goto :fail
if not exist "..\frontend\dist\index.html" (
  echo The packaged interface was not found. Extract the entire ZIP first.
  goto :fail
)
set "PY=%RAG_VENV%\Scripts\python.exe"
if not exist "%PY%" (
  echo Creating the Python environment in "%RAG_VENV%"...
  py -3.12 -m venv "%RAG_VENV%" || py -3.11 -m venv "%RAG_VENV%" || py -3.10 -m venv "%RAG_VENV%" || python -m venv "%RAG_VENV%"
  if errorlevel 1 goto :fail
)
"%PY%" -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), 'Use Python 3.10, 3.11 or 3.12'" || goto :fail
set "REQ=requirements.txt"
set "MARKER=%RAG_VENV%\.retrieval-release-1"
set "SERVE_OPTIONS="
if /i "%~1"=="--dev" (
  set "REQ=requirements-dev.txt"
  set "MARKER=%RAG_VENV%\.retrieval-dev-1"
  set "SERVE_OPTIONS=--no-browser"
)
if not exist "%MARKER%" (
  echo Installing %REQ% in "%RAG_VENV%"...
  "%PY%" -m pip install -r "%REQ%"
  if errorlevel 1 goto :fail
  echo installed> "%MARKER%"
  echo installed> "%RAG_VENV%\.retrieval-release-1"
)
if not exist .env copy .env.example .env >nul
echo The launcher will select an available local port and display the app URL.
echo MiniLM is cached under "%RAG_HOME%\.cache". Keep this window open during use.
"%PY%" -m scripts.serve %SERVE_OPTIONS%
if errorlevel 1 goto :fail
exit /b 0
:fail
echo Startup failed. Check the error message above.
pause
exit /b 1
