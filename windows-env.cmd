@echo off
rem Called inside the launcher's setlocal. Nothing here changes the system environment.
set "RAG_HOME=D:\adaptive-rag"
if not exist "D:\" (
  echo Drive D is unavailable. Connect it and run the launcher again.
  exit /b 1
)
set "RAG_VENV=%RAG_HOME%\backend\.venv"
set "RAG_DATA_DIR=%RAG_HOME%\backend\data"
set "TEMP=%RAG_HOME%\.cache\tmp"
set "TMP=%TEMP%"
set "TMPDIR=%TEMP%"
set "PIP_CACHE_DIR=%RAG_HOME%\.cache\pip"
set "npm_config_cache=%RAG_HOME%\.cache\npm"
set "PYTHONDONTWRITEBYTECODE=1"
for %%G in ("%TEMP%" "%RAG_DATA_DIR%" "%PIP_CACHE_DIR%" "%npm_config_cache%") do (
  if not exist "%%~G\" mkdir "%%~G"
  if not exist "%%~G\" goto :unavailable
)
echo App storage is %RAG_DATA_DIR%
exit /b 0

:unavailable
echo Could not create the application folders in "%RAG_HOME%". Check permissions and free space.
exit /b 1
