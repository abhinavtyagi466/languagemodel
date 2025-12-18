@echo off
set /p IP="Enter AWS Instance Public IP: "
set KEY_PATH="synapse-key.pem"

echo.
echo Downloading trained model from AWS (%IP%)...
echo.

scp -i %KEY_PATH% ubuntu@%IP%:~/slm_v1/unsloth.Q4_K_M.gguf ./synapse-slm.gguf

echo.
echo Download Complete!
echo You can now run start_server.bat
pause
