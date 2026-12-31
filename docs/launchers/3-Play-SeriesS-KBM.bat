@echo off
setlocal
title Vesuvite - Series S (Keyboard + Mouse)
set "VSV_ROOT=%~dp0"
if "%VSV_ROOT:~-1%"=="\" set "VSV_ROOT=%VSV_ROOT:~0,-1%"

if not exist "%VSV_ROOT%\game-dir.txt" (
    echo ERROR: game-dir.txt not found!
    echo Please run 1-Select-Game-Folder.bat first to choose your game folder.
    pause
    exit /b 1
)

rem Keep UTF-8 (code page 65001) active for game-dir.txt, PowerShell, and vesuvite.exe output; restore before exit.
set "VSV_OLD_CP="
for /f "tokens=2 delims=:." %%c in ('chcp') do set /a "VSV_OLD_CP=%%c"
chcp 65001 >nul
set /p "VSV_GAME_DIR="<"%VSV_ROOT%\game-dir.txt"
set "VSV_GAME_DIR=%VSV_GAME_DIR:"=%"
if "%VSV_GAME_DIR:~-1%"=="\" set "VSV_GAME_DIR=%VSV_GAME_DIR:~0,-1%"
set "VSV_GAME_EXE=%VSV_GAME_DIR%\game_scarlett_master.exe"

if not exist "%VSV_GAME_EXE%" (
    echo ERROR: game_scarlett_master.exe not found at:
    echo   %VSV_GAME_EXE%
    echo Please re-run 1-Select-Game-Folder.bat and pick the correct folder.
    pause
    if defined VSV_OLD_CP chcp %VSV_OLD_CP% >nul
    exit /b 1
)

if not exist "%VSV_ROOT%\cache" mkdir "%VSV_ROOT%\cache"
if not exist "%VSV_ROOT%\data" mkdir "%VSV_ROOT%\data"
if not exist "%VSV_ROOT%\logs" mkdir "%VSV_ROOT%\logs"

set "VSV_CACHE_DIR=%VSV_ROOT%\cache"
set "VSV_DATA_DIR=%VSV_ROOT%\data"
set "VSV_DLSS_PATH=%VSV_ROOT%\bin\dlss"
set "VSV_CONTROLS=mnk"
set "VSV_CONTROLS_INI=%VSV_ROOT%\controls.ini"
set "VSV_PROMPTS=keys"
set "VSV_MOUSE_CAMERA=direct"
set "VSV_KEYBOARD_DRIVING=1"
set "VSV_VEHICLE_AUTO_CENTER=0"
set "VSV_DISPLAY_MODE=borderless"

echo Starting Vesuvite (Series S, Keyboard + Mouse)...
echo Game:     %VSV_GAME_DIR%
echo Mode:     Keyboard + Mouse (PC key prompts, direct 1:1 mouse, keyboard driving)
echo Data:     %VSV_DATA_DIR%
echo Cache:    %VSV_CACHE_DIR%
echo In-game:  F10 = Settings, F9 = Overlay, F7 = 1st-Person, Alt+Enter = Fullscreen
echo.

pushd "%VSV_ROOT%"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$u = [System.Text.UTF8Encoding]::new($false); [Console]::InputEncoding = $u; [Console]::OutputEncoding = $u; $OutputEncoding = $u; $ErrorActionPreference = 'Continue'; $PSNativeCommandUseErrorActionPreference = $false; $log = Join-Path (Join-Path $env:VSV_ROOT 'logs') ('vesuvite-seriess-kbm-{0:yyyyMMdd-HHmmss}.log' -f (Get-Date)); Write-Host ('Log: ' + $log); $sw = [IO.StreamWriter]::new($log, $false, $u); $sw.AutoFlush = $true; try { & (Join-Path $env:VSV_ROOT 'bin\vesuvite.exe') run $env:VSV_GAME_EXE --console series-s --execute 2>&1 | ForEach-Object { $l = if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.ToString() } else { [string]$_ }; $sw.WriteLine($l); Write-Output $l }; $rc = $LASTEXITCODE } finally { $sw.Dispose() }; exit $rc"
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" pause
if defined VSV_OLD_CP chcp %VSV_OLD_CP% >nul
exit /b %RC%