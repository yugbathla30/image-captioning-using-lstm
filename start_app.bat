@echo off
rem Windows: double-click this file.
cd /d "%~dp0"
set PYTHON=python
where py >nul 2>nul && set PYTHON=py -3
%PYTHON% run.py %*
if errorlevel 1 pause
