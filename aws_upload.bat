@echo off
set /p IP="Enter AWS Instance Public IP: "
set KEY_PATH="synapse-key.pem"

echo.
echo Uploading files to AWS (%IP%)...
echo.

scp -i %KEY_PATH% Synapse_Auto_Trainer.ipynb aws_setup.sh training_data.jsonl ubuntu@%IP%:~/

echo.
echo Upload Complete!
echo Now SSH into machine and run: bash aws_setup.sh
pause
