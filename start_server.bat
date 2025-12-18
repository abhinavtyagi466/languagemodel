@echo off
title Synapse SLM Engine
echo Starting Synapse SLM Engine...
echo.
echo Model: synapse-slm.gguf
echo Context: 4096 tokens
echo.
echo Please wait for "HTTP server listening" message...
echo.

:: Run the server with strict ChatML format enforced and 'Synapse' alias
.\llama.cpp\llama_bin\llama-server.exe -m .\synapse-trained-q4.gguf -c 4096 --port 8080 --alias Synapse

pause
