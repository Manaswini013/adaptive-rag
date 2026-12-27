@echo off
setlocal EnableExtensions DisableDelayedExpansion
call "%~dp0start-app.bat" --dev
exit /b %errorlevel%
