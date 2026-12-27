@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Start the React development UI. The normal app already includes the built UI.
call "%~dp0windows-env.cmd" || goto :fail
if not exist "%RAG_DATA_DIR%\.server-port" (
  echo Start start-backend.bat and wait for the ready message first.
  goto :fail
)
cd /d "%~dp0frontend" || goto :fail
if not exist node_modules (
  call npm ci
  if errorlevel 1 goto :fail
)
call npm run dev
if errorlevel 1 goto :fail
exit /b 0
:fail
echo Frontend startup failed. Review the message above.
pause
exit /b 1
