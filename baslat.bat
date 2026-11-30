@echo off
chcp 65001 >nul
title Levha Tanima Sistemi

if not exist "venv" (
    echo [1/3] Sanal ortam olusturuluyor...
    python -m venv venv
    echo [2/3] Kutuphaneler kuruluyor (ilk seferde 2-3 dk surebilir)...
    call venv\Scripts\activate.bat
    pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call venv\Scripts\activate.bat
)

echo [3/3] Levha Tanima Sistemi baslatiliyor...
streamlit run app.py
pause