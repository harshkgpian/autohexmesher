@echo off
setlocal
cd /d "%~dp0"

set "APP_NAME=AutoHexMesher"
set "ENTRY=main.py"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found in PATH.
    pause
    exit /b 1
)

python -m PyInstaller --version >nul 2>nul
if errorlevel 1 (
    echo PyInstaller not found. Installing PyInstaller...
    python -m pip install --upgrade pyinstaller
    if errorlevel 1 (
        echo [ERROR] Failed to install PyInstaller.
        pause
        exit /b 1
    )
)

echo Cleaning previous build artifacts...
if exist "build" rmdir /s /q "build"
if exist "dist" rmdir /s /q "dist"
if exist "%APP_NAME%.spec" del /f /q "%APP_NAME%.spec"

echo.
echo Building single-file %APP_NAME%.exe...
python -m PyInstaller ^
    --noconfirm ^
    --clean ^
    --onefile ^
    --windowed ^
    --name "%APP_NAME%" ^
    --paths "." ^
    --collect-submodules gui ^
    --collect-submodules mesher ^
    --collect-submodules sketcher ^
    "%ENTRY%"

if errorlevel 1 (
    echo.
    echo [ERROR] Build failed.
    pause
    exit /b 1
)

if exist "build" rmdir /s /q "build"
if exist "%APP_NAME%.spec" del /f /q "%APP_NAME%.spec"

echo.
echo ============================================================
echo Build succeeded!
echo Output EXE: "%~dp0dist\%APP_NAME%.exe"
echo ============================================================
pause