@echo off
setlocal
cd /d "%~dp0\.."

REM A clean venv, not the system/conda Python, matters here: PyInstaller
REM bundles every importable package it finds in whatever environment
REM builds it, including ones this project never uses (e.g. building from
REM an Anaconda base env once pulled in torch/opencv/tkinter and produced
REM a 500MB+ installer instead of the ~45MB one an isolated venv gives).
if not exist .build_venv (
    echo Creating isolated build venv...
    python -m venv .build_venv
    if errorlevel 1 exit /b 1
)

echo Installing build dependencies into .build_venv...
.build_venv\Scripts\python.exe -m pip install --upgrade pip -q
.build_venv\Scripts\python.exe -m pip install -r requirements.txt pyinstaller -q
if errorlevel 1 exit /b 1

echo Building ResearchAgent.exe (onedir)...
.build_venv\Scripts\python.exe -m PyInstaller installer\research_agent.spec --distpath dist --workpath build --noconfirm
if errorlevel 1 exit /b 1

echo Done: dist\ResearchAgent\ResearchAgent.exe
endlocal
