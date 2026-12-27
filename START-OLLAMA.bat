@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Adaptive RAG v12 - local Ollama
set "RAG_LOCAL_LLM_MODEL=qwen2.5:3b"
set "RAG_LOCAL_LLM_URL=http://127.0.0.1:11434"
echo Starting Documents with local Ollama.
echo Model: %RAG_LOCAL_LLM_MODEL%
echo General knowledge requires your confirmation for each question.
echo Stop an older RAG server with Ctrl+C before starting this version.
if not exist "%~dp0start-app.bat" (
  echo Extract the complete ZIP before starting the app.
  pause
  exit /b 1
)
call "%~dp0start-app.bat"
exit /b %errorlevel%
