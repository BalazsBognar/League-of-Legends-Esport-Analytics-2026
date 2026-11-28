@echo off
set "MIKTEX_BIN=%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64"
set "DOCUMENT=thesis"

"%MIKTEX_BIN%\pdflatex.exe" --enable-installer -interaction=nonstopmode %DOCUMENT%.tex
"%MIKTEX_BIN%\bibtex.exe" %DOCUMENT%
"%MIKTEX_BIN%\pdflatex.exe" --enable-installer -interaction=nonstopmode %DOCUMENT%.tex
"%MIKTEX_BIN%\pdflatex.exe" --enable-installer -interaction=nonstopmode %DOCUMENT%.tex
