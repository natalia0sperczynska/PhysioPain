@echo off
if "%1"=="clean" (rmdir /s /q _build & goto end)
sphinx-build -b html . _build\html
:end
