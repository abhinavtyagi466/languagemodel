#!/bin/bash

# --- SYNAPSE AWS TRAINING SETUP ---
# Run this on an Ubuntu Deep Learning AMI (g4dn.xlarge recommended)

echo "Updating System..."
sudo apt-get update && sudo apt-get install -y git python3-pip

echo "Installing Dependencies..."
pip install torch torchvision torchaudio
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes huggingface_hub

echo "Setup Complete!"
echo "Now run: jupyter notebook"
echo "And upload your Synapse_Auto_Trainer.ipynb"
