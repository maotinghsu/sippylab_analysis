@echo off
setlocal
pushd "%~dp0"
if defined SIPPYLAB_PYTHON goto configured
set "SIPPYLAB_PYTHON=%USERPROFILE%\anaconda3\envs\ephys_behavior_analysis\python.exe"
:configured
if not exist "%SIPPYLAB_PYTHON%" goto missing
rem Direct python.exe launches need this environment's native SciPy/BLAS DLLs.
for %%I in ("%SIPPYLAB_PYTHON%") do set "SIPPYLAB_ENV_DIR=%%~dpI"
set "PATH=%SIPPYLAB_ENV_DIR%;%SIPPYLAB_ENV_DIR%Library\bin;%SIPPYLAB_ENV_DIR%Scripts;%PATH%"
echo GUI uses the analysis environment. Saved data previews do not require DeepLabCut.
echo Tracking and refinement use a separate optional DLC Python environment.
"%SIPPYLAB_PYTHON%" "%~dp0run_gui.py" %*
set "SIPPYLAB_EXIT=%ERRORLEVEL%"
if not "%SIPPYLAB_EXIT%"=="0" pause
popd
exit /b %SIPPYLAB_EXIT%
:missing
echo Cannot find the ephys_behavior_analysis Python:
echo "%SIPPYLAB_PYTHON%"
echo Set SIPPYLAB_PYTHON to that environment's python.exe and try again.
pause
popd
exit /b 1
