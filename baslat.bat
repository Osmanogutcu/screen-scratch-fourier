@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   Screen Scratch Fourier - Web ^& Mobil PWA Sunucusu
echo ============================================================
echo.
if not exist ".venv\Scripts\python.exe" (
    echo [HATA] .venv bulunamadi. Once Python sanal ortamini olusturun.
    pause
    exit /b 1
)
for /f "usebackq delims=" %%I in (`.\.venv\Scripts\python.exe -c "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(('8.8.8.8',80)); print(s.getsockname()[0]); s.close()" 2^>nul`) do set LAN_IP=%%I
echo   Bilgisayar : http://127.0.0.1:8000
if defined LAN_IP echo   Telefon    : http://%LAN_IP%:8000  (ayni Wi-Fi agindan)
echo.
echo   Sunucu baslatiliyor, tarayici 3 saniye icinde acilacak...
echo   Durdurmak icin bu pencerede Ctrl + C tuslarina basin.
echo ============================================================
start "" /b cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 0.0.0.0 --port 8000
pause
