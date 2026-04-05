@echo off
REM ---------------------------------------------------------------
REM  run.bat  — quick test: run pipeline on a single PMY image
REM
REM  Usage:
REM    run.bat
REM      Uses the default image below. Edit IMAGE= to change it.
REM
REM    run.bat "MMY 2K-PBC Train (42).png" easy 2
REM      Arg 1: filename inside the PMY folder
REM      Arg 2: difficulty  (easy / medium / hard)
REM      Arg 3: index       (1 / 2 / 3)
REM ---------------------------------------------------------------

cd /d "%~dp0"

REM --- defaults (edit these) ---
set IMAGE=MMY 2K-PBC Train (1).png
set DIFF=easy
set IDX=1

REM --- override with CLI args if provided ---
if not "%~1"=="" set IMAGE=%~1
if not "%~2"=="" set DIFF=%~2
if not "%~3"=="" set IDX=%~3

python pipeline.py ^
  --input      "Naturalize Dataset/Naturalize Dataset/PMY/%IMAGE%" ^
  --output     "Results 2026 IIP - GroupXXX/Results 2026 IIP - GroupXXX/" ^
  --difficulty %DIFF% ^
  --index      %IDX% ^
  --gt_dir     "Ground Truth/Ground Truth/PMY/"

echo.
echo Montage saved to output\
pause
