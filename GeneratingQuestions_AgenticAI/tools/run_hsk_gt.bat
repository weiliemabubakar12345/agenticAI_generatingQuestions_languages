@echo off
REM zh ground truth built from the HSK list (12 items), swept with the HSK list and with the TOCFL list.
REM Run from the project folder:  tools\run_hsk_gt.bat
REM Each sweep = 12 items x 4 claimed levels = 48 calls (about 20-25 min), retried up to 3 times.
REM Results: exp\sweep_hskgt_<hsk|tocfl>\gemma4_12b.json   Logs: exp\sweep_hskgt_logs\<name>.log
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist exp\sweep_hskgt_logs mkdir exp\sweep_hskgt_logs

call :run hsk exp\zh_merge_test\hsk
call :run tocfl exp\zh_merge_test\tocfl
echo.
echo ALL DONE %date% %time%
for %%L in (hsk tocfl) do (
  if exist exp\sweep_hskgt_%%L\gemma4_12b.json (echo %%L: OK) else (echo %%L: MISSING - see exp\sweep_hskgt_logs\%%L.log)
)
exit /b 0

:run
set NAME=%1
set VOCAB_DIR=%~2
set TRY=0
:again
if exist exp\sweep_hskgt_%NAME%\gemma4_12b.json goto :eof
set /a TRY+=1
if %TRY% GTR 3 goto :eof
echo [%date% %time%] %NAME% attempt %TRY%
echo ===== attempt %TRY% %date% %time% >> exp\sweep_hskgt_logs\%NAME%.log
python -u tools\sweep_bands.py --models gemma4:12b --lang zh --lists on --items exp\groundtruth\zh_items_levels_hsk_strict.json --prompt-file exp\groundtruth\word_meaning_evaluate.txt --output-dir exp\sweep_hskgt_%NAME% >> exp\sweep_hskgt_logs\%NAME%.log 2>&1
if not exist exp\sweep_hskgt_%NAME%\gemma4_12b.json (
  echo   %NAME% did not finish, waiting 90 s before retry
  timeout /t 90 /nobreak >nul
)
goto again
