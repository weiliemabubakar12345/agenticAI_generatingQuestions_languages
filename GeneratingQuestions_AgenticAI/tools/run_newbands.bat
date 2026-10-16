@echo off
REM Re-run the level sweeps for ja, en, ko, zh with the new level bands, unattended.
REM Run from the project folder:  tools\run_newbands.bat
REM Each language is tried up to 3 times (a result file is only written when a model finishes).
REM Logs: exp\sweep_newbands_logs\<lang>.log     Done markers: exp\sweep_newbands_<lang>\gemma4_12b.json
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist exp\sweep_newbands_logs mkdir exp\sweep_newbands_logs

call :run ja "--items exp\groundtruth\ja_items_levels.json exp\groundtruth\ja_items_easy.json"
call :run en "--items exp\groundtruth\en_items_levels_ownlist_v2.json"
call :run ko "--items exp\groundtruth\ko_items_levels.json"
call :run zh "--items exp\groundtruth\zh_items_levels_tocfl.json --prompt-file exp\groundtruth\word_meaning_evaluate.txt"
echo.
echo ALL DONE %date% %time%
for %%L in (ja en ko zh) do (
  if exist exp\sweep_newbands_%%L\gemma4_12b.json (echo %%L: OK) else (echo %%L: MISSING - see exp\sweep_newbands_logs\%%L.log)
)
exit /b 0

:run
set LANGCODE=%1
set ARGS=%~2
set TRY=0
:again
if exist exp\sweep_newbands_%LANGCODE%\gemma4_12b.json goto :eof
set /a TRY+=1
if %TRY% GTR 3 goto :eof
echo [%date% %time%] %LANGCODE% attempt %TRY%
echo ===== attempt %TRY% %date% %time% >> exp\sweep_newbands_logs\%LANGCODE%.log
python -u tools\sweep_bands.py --models gemma4:12b --lang %LANGCODE% --lists on %ARGS% --output-dir exp\sweep_newbands_%LANGCODE% >> exp\sweep_newbands_logs\%LANGCODE%.log 2>&1
if not exist exp\sweep_newbands_%LANGCODE%\gemma4_12b.json (
  echo   %LANGCODE% did not finish, waiting 90 s before retry
  timeout /t 90 /nobreak >nul
)
goto again
