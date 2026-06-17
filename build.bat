@echo off
REM Build script that uses VS Developer Command Prompt environment

REM Find and run vcvars64.bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

echo.
echo ====================================
echo Building with Visual Studio environment
echo ====================================
echo.

REM Run cargo build
cargo build

echo.
echo Build complete!
