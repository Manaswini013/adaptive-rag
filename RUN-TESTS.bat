@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Adaptive RAG v12 - local tests
set "KIT=%~dp0"
set "PROJECT=%~dp0."
if not "%~1"=="" set "PROJECT=%~f1"
:check
if not defined PROJECT goto :where
if not exist "%PROJECT%\backend\tests\test_workspace.py" goto :where
if not exist "%PROJECT%\windows-env.cmd" goto :where
if not exist "%PROJECT%\start-app.bat" goto :where
if not exist "%KIT%tools\run_tests.py" goto :missing
if not exist "%KIT%test-files\rag-retrieval-230.jsonl" goto :missing
pushd "%PROJECT%" || goto :where
set "PROJECT=%CD%"
echo Testing "%PROJECT%"
call ".\windows-env.cmd" || goto :fail
set "EXE=%RAG_VENV%\Scripts\python.exe"
if not exist "%EXE%" goto :firstrun
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_NO_INPUT=1"
echo Checking test dependencies in the app's Python environment...
"%EXE%" -c "import importlib.util; assert all(importlib.util.find_spec(x) for x in 'pytest reportlab xlwt rank_bm25 chromadb rapidocr_onnxruntime sentence_transformers'.split())" >nul 2>&1
if errorlevel 1 (
    echo Installing missing test requirements. This can take several minutes.
    "%EXE%" -m pip install -r ".\backend\requirements-dev.txt" || goto :fail
)
echo Running seven local suites. MiniLM may download on first use. No API key needed.
"%EXE%" -u "%KIT%tools\run_tests.py" "%PROJECT%"
if errorlevel 1 goto :fail
popd
echo.
echo Finished. See reports inside the test kit. Check coverage even when all stages complete.
pause
exit /b 0
:where
echo Extract the whole ZIP. RUN-TESTS.bat and start-app.bat should be in the same folder.
goto :stop
:missing
echo Extract the entire combined ZIP before running this launcher.
goto :stop
:firstrun
echo Start the v12 app once with .\start-app.bat and wait for the browser.
echo Then stop the server with Ctrl+C and run this file again.
:fail
popd
:stop
echo Check the messages above. If a report was created, open the latest reports folder in the test kit.
pause
exit /b 1
