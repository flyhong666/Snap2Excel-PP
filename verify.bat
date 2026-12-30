@echo off
python "%~dp0tools\verify.py" %*
exit /b %errorlevel%
