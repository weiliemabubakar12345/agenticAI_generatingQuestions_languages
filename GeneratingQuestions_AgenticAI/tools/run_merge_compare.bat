@echo off
REM Compare Chinese word lists with the 12B reviewer, unattended: TOCFL only / merged (easier level) / merged (harder level).
REM Run from the project folder:  tools\run_merge_compare.bat
REM Each sweep = 8 conflict words x 4 claimed levels = 32 calls (about 15-20 min), retried up to 3 times.
REM Results: exp\sweep_merge_<tocfl|easy|hard>\gemma4_12b.json   Logs: exp\sweep_merge_logs\<name>.log
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist exp\sweep_merge_logs mkdir exp\sweep_merge_logs

call :run tocfl exp\zh_merge_test\tocfl
call :run easy exp\zh_merge_test\easy
call :run hard exp\zh_merge_test\hard
echo.
echo ALL DONE %date% %time%
for %%L in (tocfl easy hard) do (
  if exist exp\sweep_merge_%%L\gemma4_12b.json (echo %%L: OK) else (echo %%L: MISSING - see exp\sweep_merge_logs\%%L.log)
)
python tools\score_merge_compare.py
exit /b 0

:run
set NAME=%1
set VOCAB_DIR=%~2
set TRY=0
:again
if exist exp\sweep_merge_%NAME%\gemma4_12b.json goto :eof
set /a TRY+=1
if %TRY% GTR 3 goto :eof
echo [%date% %time%] %NAME% attempt %TRY%
echo ===== attempt %TRY% %date% %time% >> exp\sweep_merge_logs\%NAME%.log
python -u tools\sweep_bands.py --models gemma4:12b --lang zh --lists on --items exp\groundtruth\zh_items_conflict.json --prompt-file exp\groundtruth\word_meaning_evaluate.txt --output-dir exp\sweep_merge_%NAME% >> exp\sweep_merge_logs\%NAME%.log 2>&1
if not exist exp\sweep_merge_%NAME%\gemma4_12b.json (
  echo   %NAME% did not finish, waiting 90 s before retry
  timeout /t 90 /nobreak >nul
)
goto again
