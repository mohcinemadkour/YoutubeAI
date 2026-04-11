#!/usr/bin/env bash
set -e

# System libraries required by opencv-headless and ctranslate2 (faster-whisper)
apt-get update -qq
apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6

pip install --upgrade pip
pip install -r requirements.txt
