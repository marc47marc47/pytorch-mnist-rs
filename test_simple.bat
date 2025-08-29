@echo off
setlocal EnableDelayedExpansion

echo === PyTorch-RS Automated Test Script ===
echo Start time: %date% %time%
echo.

REM Configuration
set DATA_DIR=data
set RESULTS_DIR=results
set CURRENT_TIME=%date:~0,4%%date:~5,2%%date:~8,2%_%time:~0,2%%time:~3,2%%time:~6,2%
set CURRENT_TIME=%CURRENT_TIME: =0%
set RESULT_FILE=%RESULTS_DIR%\result_%CURRENT_TIME%.txt
set LATEST_RESULT=%RESULTS_DIR%\latest_result.txt

REM Create necessary directories
if not exist %DATA_DIR% mkdir %DATA_DIR%
if not exist %RESULTS_DIR% mkdir %RESULTS_DIR%

REM Step 1: Download MNIST dataset (using PowerShell for simplicity)
echo === Step 1: Download MNIST Dataset ===
echo This step is skipped for now - using dummy data instead
echo.

REM Step 2: Compile program
echo === Step 2: Compile Program ===
echo Compiling Rust program...

cargo build --release
if !errorlevel! == 0 (
    echo ✓ Compilation successful
) else (
    echo ✗ Compilation failed
    pause
    exit /b 1
)
echo.

REM Step 3: Execute training and testing
echo === Step 3: Execute Training and Testing ===
echo Starting model training...

REM Execute program and capture output
cargo run --release > "%RESULT_FILE%" 2>&1
if !errorlevel! == 0 (
    echo ✓ Training completed
) else (
    echo ✗ Training failed
    echo Error log:
    type "%RESULT_FILE%"
    pause
    exit /b 1
)

REM Display training results
echo Training results:
powershell -command "Get-Content '%RESULT_FILE%' | Select-Object -Last 5"
echo.

REM Step 4: Parse results and compare
echo === Step 4: Result Analysis and Comparison ===

REM Extract final test accuracy from output
for /f "tokens=*" %%i in ('findstr /C:"Test.*Accuracy" "%RESULT_FILE%"') do set LAST_TEST_LINE=%%i

REM Parse accuracy value
for /f "tokens=6 delims= " %%a in ("!LAST_TEST_LINE!") do (
    set FINAL_ACCURACY=%%a
    set FINAL_ACCURACY=!FINAL_ACCURACY:%%=!
)

if "!FINAL_ACCURACY!" == "" (
    echo ✗ Could not parse test results
    pause
    exit /b 1
)

echo Current results:
echo   Test Accuracy: !FINAL_ACCURACY!%%

REM Save current result summary
echo Time: %date% %time% >> "%RESULTS_DIR%\history.txt"
echo Test Accuracy: !FINAL_ACCURACY!%% >> "%RESULTS_DIR%\history.txt"
echo Result file: %RESULT_FILE% >> "%RESULTS_DIR%\history.txt"
echo --- >> "%RESULTS_DIR%\history.txt"

REM Compare with previous results
if exist "%LATEST_RESULT%" (
    echo Previous results:
    type "%LATEST_RESULT%"
    echo.
    
    for /f "tokens=3 delims= " %%a in ('findstr "Test Accuracy" "%LATEST_RESULT%"') do (
        set PREV_ACCURACY=%%a
        set PREV_ACCURACY=!PREV_ACCURACY:%%=!
    )
    
    echo Comparing !FINAL_ACCURACY! with !PREV_ACCURACY!
    
    REM Simple string comparison for improvement check
    if "!FINAL_ACCURACY!" GTR "!PREV_ACCURACY!" (
        echo 🎉 Results improved! Accuracy increased from !PREV_ACCURACY!%% to !FINAL_ACCURACY!%%
    ) else if "!FINAL_ACCURACY!" EQU "!PREV_ACCURACY!" (
        echo 📊 Results unchanged
    ) else (
        echo 📉 Results declined from !PREV_ACCURACY!%% to !FINAL_ACCURACY!%%
    )
) else (
    echo ℹ️  First run - no historical results to compare
)

REM Update latest results
echo Time: %date% %time% > "%LATEST_RESULT%"
echo Test Accuracy: !FINAL_ACCURACY!%% >> "%LATEST_RESULT%"

echo.
echo === Test Complete ===
echo End time: %date% %time%
echo Result file: %RESULT_FILE%
echo History file: %RESULTS_DIR%\history.txt

echo ✅ All steps completed!
pause