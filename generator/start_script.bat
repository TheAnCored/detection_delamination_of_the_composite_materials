@echo off
cd /d "%~dp0"

set PYTHONHOME=
set PYTHONPATH=

"C:\Program Files\Fidesys\CAE-Fidesys-8.1\preprocessor\bin\python3\python.exe" python_script.py ^
  --fidesys-path "C:\Program Files\Fidesys\CAE-Fidesys-8.1" ^
  --center-min -40 ^
  --center-max 140 ^
  --width-min 40 ^
  --width-max 200 ^
  --num-cases 100 ^
  --output-dir results_100_cases ^
  --stop-on-error

pause