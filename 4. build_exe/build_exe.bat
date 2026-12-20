@echo off
setlocal enabledelayedexpansion

set "BUILD_DIR=%~dp0"
if "%BUILD_DIR:~-1%"=="\" set "BUILD_DIR=%BUILD_DIR:~0,-1%"
for %%I in ("%BUILD_DIR%\..") do set "REPO_ROOT=%%~fI"
set "SRC_PROJECT=%REPO_ROOT%\3_imagehash_finder"

echo ============================================================
echo   Vietnamese Font Finder - 1-Click Single EXE Builder
echo ============================================================
echo Build folder:  %BUILD_DIR%
echo Source folder: %SRC_PROJECT%
echo.

:: 1. Check required tools
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found in PATH.
    goto :fail
)

python -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] PyInstaller not installed. Run: pip install pyinstaller
    goto :fail
)

where cargo >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Rust cargo not found in PATH.
    goto :fail
)

:: 2. Verify source files exist (NEVER move from 3_imagehash_finder)
if not exist "%SRC_PROJECT%\flask_app.py" (
    echo [ERROR] Missing "%SRC_PROJECT%\flask_app.py"
    goto :fail
)
if not exist "%SRC_PROJECT%\font_hash.json" (
    echo [ERROR] Missing "%SRC_PROJECT%\font_hash.json"
    goto :fail
)
if not exist "%SRC_PROJECT%\templates\index2.html" (
    echo [ERROR] Missing "%SRC_PROJECT%\templates\index2.html"
    goto :fail
)

:: 3. Copy source files into staging/ (COPY ONLY, original files untouched)
echo [1/5] Copying required files into staging\ ...
if exist "%BUILD_DIR%\staging" rmdir /s /q "%BUILD_DIR%\staging"
mkdir "%BUILD_DIR%\staging\templates"

copy /y "%SRC_PROJECT%\flask_app.py" "%BUILD_DIR%\staging\flask_app.py" >nul || goto :fail
copy /y "%SRC_PROJECT%\font_hash.json" "%BUILD_DIR%\staging\font_hash.json" >nul || goto :fail
copy /y "%SRC_PROJECT%\templates\index2.html" "%BUILD_DIR%\staging\templates\index2.html" >nul || goto :fail
copy /y "%BUILD_DIR%\launcher_core.py" "%BUILD_DIR%\staging\launcher_core.py" >nul || goto :fail

:: 4. Build Flask app with PyInstaller (--onedir for instant startup after extraction)
echo [2/5] Building Flask core with PyInstaller (--onedir)...
if exist "%BUILD_DIR%\build_tmp" rmdir /s /q "%BUILD_DIR%\build_tmp"
mkdir "%BUILD_DIR%\build_tmp"

python -m PyInstaller ^
    --onedir ^
    --noupx ^
    --noconfirm ^
    --clean ^
    --name FontFinder_core ^
    --paths "%BUILD_DIR%\staging" ^
    --distpath "%BUILD_DIR%\build_tmp\dist" ^
    --workpath "%BUILD_DIR%\build_tmp\work" ^
    --specpath "%BUILD_DIR%\build_tmp" ^
    --hidden-import flask_app ^
    --hidden-import scipy.ndimage ^
    --hidden-import imagehash ^
    --hidden-import PIL.Image ^
    --hidden-import PIL.ImageDraw ^
    --hidden-import PIL.ImageFont ^
    --hidden-import PIL.ImageOps ^
    --exclude-module tkinter ^
    --exclude-module matplotlib ^
    --exclude-module pytest ^
    --exclude-module IPython ^
    --exclude-module jupyter ^
    --exclude-module notebook ^
    --exclude-module torch ^
    --exclude-module torchvision ^
    --exclude-module torchaudio ^
    --exclude-module pandas ^
    --exclude-module cv2 ^
    --exclude-module sklearn ^
    --exclude-module sympy ^
    --exclude-module pyarrow ^
    --exclude-module tensorflow ^
    --exclude-module onnxruntime ^
    --exclude-module numba ^
    --exclude-module llvmlite ^
    --exclude-module PyQt5 ^
    --exclude-module PyQt6 ^
    --exclude-module PySide6 ^
    --exclude-module transformers ^
    --exclude-module timm ^
    --exclude-module triton ^
    --exclude-module sam3 ^
    "%BUILD_DIR%\staging\launcher_core.py"
if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    goto :fail
)

:: Copy editable assets cleanly into the root of FontFinder_core\
mkdir "%BUILD_DIR%\build_tmp\dist\FontFinder_core\templates"
copy /y "%BUILD_DIR%\staging\font_hash.json" "%BUILD_DIR%\build_tmp\dist\FontFinder_core\font_hash.json" >nul || goto :fail
copy /y "%BUILD_DIR%\staging\templates\index2.html" "%BUILD_DIR%\build_tmp\dist\FontFinder_core\templates\index2.html" >nul || goto :fail

:: 5. Zip the --onedir bundle
echo [3/5] Compressing app bundle into bundle.zip...
python "%BUILD_DIR%\zip_bundle.py" "%BUILD_DIR%\build_tmp\dist\FontFinder_core" "%BUILD_DIR%\build_tmp\bundle.zip"
if errorlevel 1 (
    echo [ERROR] Failed to create bundle.zip.
    goto :fail
)

:: 6. Build ultra-lightweight Rust bootstrapper
echo [4/5] Building Rust stub launcher (cargo build --release)...
pushd "%BUILD_DIR%\rust_launcher"
cargo build --release
if errorlevel 1 (
    popd
    echo [ERROR] Cargo build failed.
    goto :fail
)
popd

:: 7. Append bundle.zip to Rust stub to create a single self-extracting FontFinder.exe
echo [5/5] Combining Rust stub + bundle.zip into dist\FontFinder.exe...
if not exist "%BUILD_DIR%\dist" mkdir "%BUILD_DIR%\dist"
if exist "%BUILD_DIR%\dist\FontFinder.exe" del /f /q "%BUILD_DIR%\dist\FontFinder.exe"

copy /b "%BUILD_DIR%\rust_launcher\target\release\fontfinder_stub.exe" + "%BUILD_DIR%\build_tmp\bundle.zip" "%BUILD_DIR%\dist\FontFinder.exe" >nul
if errorlevel 1 (
    echo [ERROR] Failed to combine stub and bundle.zip.
    goto :fail
)

echo.
echo ============================================================
echo   BUILD SUCCEEDED!
echo   Output: %BUILD_DIR%\dist\FontFinder.exe
echo ============================================================
for %%F in ("%BUILD_DIR%\dist\FontFinder.exe") do echo   Size:   %%~zF bytes
echo.
if not "%NO_PAUSE%"=="1" pause
exit /b 0

:fail
echo.
echo [BUILD FAILED] Please check the error messages above.
if not "%NO_PAUSE%"=="1" pause
exit /b 1
