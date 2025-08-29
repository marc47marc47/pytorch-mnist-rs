@echo off
setlocal EnableDelayedExpansion

REM PyTorch-RS 自動化測試腳本 (Windows 版本)
REM 功能: 1. 下載MNIST數據集 2. 訓練模型 3. 測試結果 4. 比較歷史結果

echo === PyTorch-RS 自動化測試腳本 ===
echo 開始時間: %date% %time%
echo.

REM 配置
set MNIST_URL_BASE=http://yann.lecun.com/exdb/mnist
set DATA_DIR=data
set RESULTS_DIR=results
set CURRENT_TIME=%date:~0,4%%date:~5,2%%date:~8,2%_%time:~0,2%%time:~3,2%%time:~6,2%
set CURRENT_TIME=%CURRENT_TIME: =0%
set RESULT_FILE=%RESULTS_DIR%\result_%CURRENT_TIME%.txt
set LATEST_RESULT=%RESULTS_DIR%\latest_result.txt

REM 創建必要目錄
if not exist %DATA_DIR% mkdir %DATA_DIR%
if not exist %RESULTS_DIR% mkdir %RESULTS_DIR%

REM 步驟 1: 下載 MNIST 數據集
echo === 步驟 1: 下載 MNIST 數據集 ===

REM 檢查是否有下載工具
where curl >nul 2>&1
if !errorlevel! == 0 (
    set DOWNLOAD_CMD=curl -L
    set DOWNLOAD_OPTS=-o
) else (
    where wget >nul 2>&1
    if !errorlevel! == 0 (
        set DOWNLOAD_CMD=wget -q --show-progress
        set DOWNLOAD_OPTS=-O
    ) else (
        echo 錯誤: 需要 curl 或 wget 來下載文件
        pause
        exit /b 1
    )
)

REM MNIST 數據集文件列表
set FILES=train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz

for %%f in (%FILES%) do (
    if not exist "%DATA_DIR%\%%f" (
        echo → 正在下載 %%f...
        !DOWNLOAD_CMD! "%MNIST_URL_BASE%/%%f" !DOWNLOAD_OPTS! "%DATA_DIR%\%%f"
        if !errorlevel! == 0 (
            echo ✓ %%f 下載完成
        ) else (
            echo ✗ %%f 下載失敗
            pause
            exit /b 1
        )
    ) else (
        echo ✓ %%f 已存在，跳過下載
    )
)

REM 解壓文件
echo → 解壓數據文件...
pushd %DATA_DIR%
for %%f in (*.gz) do (
    if not exist "%%~nf" (
        REM 使用 PowerShell 解壓 gzip 文件
        powershell -command "& { $input = [System.IO.File]::OpenRead('%%f'); $output = [System.IO.File]::Create('%%~nf'); $gzipStream = New-Object System.IO.Compression.GzipStream $input, ([IO.Compression.CompressionMode]::Decompress); $gzipStream.CopyTo($output); $gzipStream.Close(); $output.Close(); $input.Close() }"
        echo ✓ 解壓 %%f
    ) else (
        echo ✓ %%~nf 已存在
    )
)
popd

REM 將文件複製到根目錄以便程序讀取
copy "%DATA_DIR%\train-images-idx3-ubyte" "train-images.idx3-ubyte" >nul 2>&1
copy "%DATA_DIR%\train-labels-idx1-ubyte" "train-labels.idx1-ubyte" >nul 2>&1
copy "%DATA_DIR%\t10k-images-idx3-ubyte" "t10k-images.idx3-ubyte" >nul 2>&1
copy "%DATA_DIR%\t10k-labels-idx1-ubyte" "t10k-labels.idx1-ubyte" >nul 2>&1

echo ✓ MNIST 數據集準備完成
echo.

REM 步驟 2: 編譯程序
echo === 步驟 2: 編譯程序 ===
echo → 正在編譯 Rust 程序...

cargo build --release
if !errorlevel! == 0 (
    echo ✓ 編譯成功
) else (
    echo ✗ 編譯失敗
    pause
    exit /b 1
)
echo.

REM 步驟 3: 執行訓練和測試
echo === 步驟 3: 執行訓練和測試 ===
echo → 開始訓練模型...

REM 執行程序並捕獲輸出
cargo run --release > "%RESULT_FILE%" 2>&1
if !errorlevel! == 0 (
    echo ✓ 訓練完成
) else (
    echo ✗ 訓練失敗
    echo 錯誤日誌:
    type "%RESULT_FILE%"
    pause
    exit /b 1
)

REM 顯示訓練結果
echo → 訓練結果:
powershell -command "Get-Content '%RESULT_FILE%' | Select-Object -Last 10"
echo.

REM 步驟 4: 解析結果並比較
echo === 步驟 4: 結果分析和比較 ===

REM 從輸出中提取最終測試準確度
for /f "tokens=*" %%i in ('findstr /C:"Test.*Accuracy" "%RESULT_FILE%"') do set LAST_TEST_LINE=%%i
for /f "tokens=6 delims= " %%a in ("%LAST_TEST_LINE%") do (
    set FINAL_ACCURACY=%%a
    set FINAL_ACCURACY=!FINAL_ACCURACY:~0,-1!
)

for /f "tokens=*" %%i in ('findstr /C:"Test.*Loss" "%RESULT_FILE%"') do set LAST_LOSS_LINE=%%i
for /f "tokens=3 delims= " %%a in ("%LAST_LOSS_LINE%") do (
    set FINAL_LOSS=%%a
    set FINAL_LOSS=!FINAL_LOSS:,=!
)

if "!FINAL_ACCURACY!" == "" (
    echo ✗ 無法解析測試結果
    pause
    exit /b 1
)

echo 當前結果:
echo   測試準確度: !FINAL_ACCURACY!%%
echo   測試損失: !FINAL_LOSS!

REM 保存當前結果摘要
echo 時間: %date% %time% >> "%RESULTS_DIR%\history.txt"
echo 測試準確度: !FINAL_ACCURACY!%% >> "%RESULTS_DIR%\history.txt"
echo 測試損失: !FINAL_LOSS! >> "%RESULTS_DIR%\history.txt"
echo 詳細結果文件: %RESULT_FILE% >> "%RESULTS_DIR%\history.txt"
echo --- >> "%RESULTS_DIR%\history.txt"

REM 與上次結果比較
if exist "%LATEST_RESULT%" (
    echo 上次結果:
    type "%LATEST_RESULT%"
    echo.
    
    for /f "tokens=2 delims= " %%a in ('findstr "測試準確度" "%LATEST_RESULT%"') do (
        set PREV_ACCURACY=%%a
        set PREV_ACCURACY=!PREV_ACCURACY:~0,-1!
    )
    
    REM 簡單的數值比較 (由於 batch 限制，使用字符串比較)
    if "!FINAL_ACCURACY!" GTR "!PREV_ACCURACY!" (
        echo 🎉 結果有進步! 準確度從 !PREV_ACCURACY!%% 提升到 !FINAL_ACCURACY!%%
    ) else if "!FINAL_ACCURACY!" EQU "!PREV_ACCURACY!" (
        echo 📊 結果相同，準確度沒有變化
    ) else (
        echo 📉 結果退步了，準確度從 !PREV_ACCURACY!%% 下降到 !FINAL_ACCURACY!%%
    )
) else (
    echo ℹ️  這是第一次運行，沒有歷史結果可比較
)

REM 更新最新結果
echo 時間: %date% %time% > "%LATEST_RESULT%"
echo 測試準確度: !FINAL_ACCURACY!%% >> "%LATEST_RESULT%"
echo 測試損失: !FINAL_LOSS! >> "%LATEST_RESULT%"

echo.
echo === 測試完成 ===
echo 結束時間: %date% %time%
echo 結果文件: %RESULT_FILE%
echo 歷史記錄: %RESULTS_DIR%\history.txt

REM 清理臨時文件
echo → 清理臨時文件...
del train-images.idx3-ubyte train-labels.idx1-ubyte t10k-images.idx3-ubyte t10k-labels.idx1-ubyte >nul 2>&1

echo ✅ 所有步驟完成!
pause