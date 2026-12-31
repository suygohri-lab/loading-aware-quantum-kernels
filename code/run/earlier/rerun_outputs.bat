@echo off
rem Regenerate the analysis, Online Resources, figures and tables from results_v2 (no new experiments; seconds).
rem Usage, in a terminal opened in this "code" folder:   rerun_outputs.bat
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set OUT=results_v2
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
python design_choices\surrogate_study.py --out %OUT% --analyse-only > %OUT%\log_surrogate_analyse.txt 2>&1 || goto :fail
python common_encodings\lever_table.py --results %OUT% > %OUT%\log_lever_table.txt 2>&1 || goto :fail
python common_encodings\v2_analysis.py --results %OUT% > %OUT%\log_v2_analysis.txt 2>&1 || goto :fail
python figures\earlier\make_online_resources.py --results %OUT% --out ..\paper\online_resources > %OUT%\log_online_resources.txt 2>&1 || goto :fail
python figures\earlier\make_figures.py --results %OUT% --out %OUT%\figs > %OUT%\log_figures.txt 2>&1 || goto :fail
python figures\earlier\make_tables.py --results %OUT% --out %OUT%\tables > %OUT%\log_tables.txt 2>&1 || goto :fail
echo Copying tables (except tab_env.tex) and figures into paper\manuscript ...
for %%f in (%OUT%\tables\tab_*.tex) do if /I not "%%~nxf"=="tab_env.tex" copy /Y "%%f" ..\paper\manuscript\tables\ >nul
copy /Y %OUT%\figs\*.pdf ..\paper\manuscript\figs\ >nul
echo DONE. Recompile main.tex (pdflatex, bibtex, pdflatex, pdflatex).
goto :eof
:fail
echo A STEP FAILED - open the newest %OUT%\log_*.txt and send it to Claude.
exit /b 1
