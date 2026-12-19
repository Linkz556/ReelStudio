@echo off
rem Start ReelStudio on Windows (run setup first). Extra options: --no-browser --process-inbox
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo ReelStudio is not installed yet ^(no .venv^). See README, "Windows".
  exit /b 1
)
".venv\Scripts\python.exe" -m app.launcher start %*
