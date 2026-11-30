
import os
import io
import time
import math
import json
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st

from core.image_ops import (
    compute_image_metrics,
    to_grayscale_bgr,
    apply_blur,
    compare_all_blurs,
    apply_clahe_lab,
    apply_hist_equalization,
    apply_unsharp_mask,
    compare_enhancements,
    apply_threshold,
    compare_all_thresholds,
    apply_morphology,
    compare_all_morphology,
    apply_edge_detection,
    compare_all_edges,
    compare_contours,
    apply_kmeans,
    apply_mean_shift,
    run_watershed_pipeline,
    run_classic_pipeline,
    apply_sift_homography,
    detect_sign_classic_hsv,
    detect_sign_classic_hsv_with_boxes,
    apply_pencil_sketch,
    simulate_degradation,
)
from core.model_bridge import (
    CLASS_NAMES,
    get_sign_category,
    load_cnn_model,
    load_yolo_model,
    predict_cnn,
    predict_yolo,
    get_sample_gallery,
    get_random_test_sample,
)

# ==============================================================================
# 1. SAYFA KONFİGÜRASYONU
# ==============================================================================
st.set_page_config(
    page_title="Levha Tanıma Sistemi — Trafik Levhası Görüntü İşleme & YZ",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# 2. MOBİL UYGULAMA & VISIONOS STİLİ CANLI TASARIM SİSTEMİ (CSS)
# ==============================================================================
APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root {
    --bg-primary: #070b14;
    --bg-secondary: #0d1322;
    --surface-card: rgba(20, 31, 56, 0.88);
    --surface-elevated: rgba(28, 42, 74, 0.94);
    --border-subtle: rgba(148, 163, 184, 0.24);
    --border-accent: rgba(99, 102, 241, 0.52);
    --text-primary: #ffffff;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --accent-blue: #3b82f6;
    --accent-indigo: #6366f1;
    --accent-cyan: #22d3ee;
    --accent-emerald: #10b981;
    --accent-amber: #f59e0b;
    --accent-rose: #f43f5e;
    --radius-xl: 22px;
    --radius-lg: 16px;
    --radius-md: 12px;
    --shadow-soft: 0 12px 32px rgba(0, 0, 0, 0.42);
    --shadow-glow: 0 0 28px rgba(59, 130, 246, 0.25);
}

/* Global Typography & Canvas */
html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: #ffffff !important;
}

.stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(59, 130, 246, 0.24) 0%, transparent 38%),
        radial-gradient(circle at 88% 12%, rgba(139, 92, 246, 0.22) 0%, transparent 36%),
        radial-gradient(circle at 50% 95%, rgba(6, 182, 212, 0.14) 0%, transparent 42%),
        linear-gradient(180deg, #090e1a 0%, #0d1529 100%) !important;
}

/* TÜM SİYAH / KOYU YAZILARI PARLAK BEYAZA ÇEK (OKUNABİLİRLİK FİX) */
.stApp p, .stApp span, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    color: #f8fafc !important;
}
.stApp [data-testid="stCaptionContainer"] p {
    color: #93c5fd !important;
    font-weight: 700 !important;
    letter-spacing: 0.4px;
}

/* Selectbox, TextInput, FileUploader, Expander Koyu Arka Plan + Beyaz Yazı */
div[data-baseweb="select"] > div {
    background-color: #16223d !important;
    border: 1px solid rgba(96, 165, 250, 0.48) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
}
div[data-baseweb="select"] span, div[data-baseweb="select"] input {
    color: #ffffff !important;
}
ul[data-baseweb="menu"] {
    background-color: #16223d !important;
    border: 1px solid rgba(96, 165, 250, 0.45) !important;
}
ul[data-baseweb="menu"] li {
    color: #ffffff !important;
}
ul[data-baseweb="menu"] li:hover {
    background-color: #2563eb !important;
}
input[type="text"] {
    background-color: #16223d !important;
    color: #ffffff !important;
    border: 1px solid rgba(96, 165, 250, 0.45) !important;
    border-radius: 10px !important;
}
section[data-testid="stFileUploaderDropzone"] {
    background-color: rgba(22, 34, 61, 0.88) !important;
    border: 1.5px dashed rgba(56, 189, 248, 0.6) !important;
    border-radius: 14px !important;
}
section[data-testid="stFileUploaderDropzone"] * {
    color: #f1f5f9 !important;
}
details[data-testid="stExpander"] {
    background: rgba(20, 31, 56, 0.85) !important;
    border: 1px solid rgba(148, 163, 184, 0.25) !important;
    border-radius: 14px !important;
}
details[data-testid="stExpander"] summary * {
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* Main container spacing */
.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 3rem !important;
    max-width: 1440px !important;
}

/* Hide default Streamlit chrome for app-like feel */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(9, 14, 26, 0.72) !important;
    backdrop-filter: blur(12px);
}

/* Sidebar Mobile-App Dock Style */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1529 0%, #090e1a 100%) !important;
    border-right: 1px solid rgba(96, 165, 250, 0.24) !important;
}
section[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem !important;
}

/* App Brand Header in Sidebar */
.app-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 14px 16px;
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.42), rgba(124, 58, 237, 0.35));
    border: 1px solid rgba(129, 140, 248, 0.55);
    border-radius: 18px;
    margin-bottom: 16px;
    box-shadow: 0 8px 24px rgba(37, 99, 235, 0.28);
}
.app-brand-icon {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, #3b82f6, #8b5cf6);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    box-shadow: 0 4px 16px rgba(59, 130, 246, 0.55);
}
.app-brand-title {
    font-size: 16px;
    font-weight: 800;
    color: #ffffff !important;
    line-height: 1.15;
    letter-spacing: -0.3px;
}
.app-brand-sub {
    font-size: 11px;
    font-weight: 600;
    color: #bae6fd !important;
    margin-top: 2px;
}

/* Sidebar Navigation Radio Styling -> Mobile App Pill List */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 6px !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: rgba(30, 41, 70, 0.72) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 14px !important;
    padding: 10px 14px !important;
    margin: 0 !important;
    transition: all 0.18s ease !important;
    cursor: pointer !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(37, 99, 235, 0.38) !important;
    border-color: rgba(96, 165, 250, 0.65) !important;
    transform: translateX(3px);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, #2563eb, #6366f1) !important;
    border: 1px solid #93c5fd !important;
    box-shadow: 0 4px 18px rgba(59, 130, 246, 0.45) !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    font-size: 13.5px !important;
    font-weight: 700 !important;
    color: #ffffff !important;
}

/* Horizontal Radio -> iOS Segmented Control */
div[data-testid="stHorizontalBlock"] div[role="radiogroup"],
.main div[role="radiogroup"][aria-orientation="horizontal"] {
    background: rgba(20, 31, 56, 0.9);
    padding: 6px;
    border-radius: 16px;
    border: 1px solid rgba(96, 165, 250, 0.28);
    display: inline-flex;
    flex-wrap: wrap;
    gap: 6px;
}
.main div[role="radiogroup"] > label {
    background: rgba(30, 41, 70, 0.55) !important;
    border: 1px solid transparent !important;
    border-radius: 11px !important;
    padding: 7px 14px !important;
    transition: all 0.16s ease !important;
}
.main div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, #2563eb, #7c3aed) !important;
    border-color: #93c5fd !important;
    box-shadow: 0 4px 14px rgba(59, 130, 246, 0.45) !important;
}
.main div[role="radiogroup"] > label p {
    font-size: 13px !important;
    font-weight: 700 !important;
    color: #ffffff !important;
}

/* Top App Hero Card */
.hero-card {
    background: linear-gradient(125deg, #1d4ed8 0%, #4f46e5 48%, #0f172a 100%);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(147, 197, 253, 0.45);
    border-radius: var(--radius-xl);
    padding: 22px 28px;
    margin-bottom: 20px;
    box-shadow: var(--shadow-soft), var(--shadow-glow);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 16px;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 800;
    letter-spacing: 0.4px;
    text-transform: uppercase;
    background: rgba(34, 211, 238, 0.2);
    color: #67e8f9 !important;
    border: 1px solid rgba(34, 211, 238, 0.5);
    margin-bottom: 8px;
}
.hero-title {
    font-size: 26px;
    font-weight: 800;
    color: #ffffff !important;
    letter-spacing: -0.6px;
    margin: 0;
    line-height: 1.2;
}
.hero-desc {
    font-size: 13.5px;
    color: #e0e7ff !important;
    margin-top: 6px;
    max-width: 760px;
    line-height: 1.5;
}
.status-chip-group {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}
.status-chip {
    padding: 7px 13px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid var(--border-subtle);
    color: #ffffff !important;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}
.chip-ok { border-color: #34d399; color: #6ee7b7 !important; }
.chip-warn { border-color: #fbbf24; color: #fde68a !important; }
.chip-info { border-color: #60a5fa; color: #bfdbfe !important; }

/* Section Headers */
.section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 18px 0 12px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(96, 165, 250, 0.25);
}
.section-title {
    font-size: 18px;
    font-weight: 800;
    color: #ffffff !important;
    letter-spacing: -0.3px;
    margin: 0;
}
.section-subtitle {
    font-size: 12.5px;
    color: #cbd5e1 !important;
    margin-top: 2px;
}

/* Glassmorphism Cards */
.app-card {
    background: var(--surface-card);
    backdrop-filter: blur(14px);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg);
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
}
.app-card-elevated {
    background: var(--surface-elevated);
    border: 1px solid rgba(96, 165, 250, 0.3);
    border-radius: var(--radius-xl);
    padding: 20px 22px;
    margin-bottom: 16px;
    box-shadow: var(--shadow-soft);
}

/* Prediction Cards */
.pred-card {
    background: rgba(15, 23, 42, 0.92);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 16px 18px;
    margin-bottom: 12px;
    position: relative;
    overflow: hidden;
}
.pred-card-ok {
    border-left: 5px solid var(--accent-emerald);
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.12) 0%, rgba(15, 23, 42, 0.92) 45%);
}
.pred-card-err {
    border-left: 5px solid var(--accent-rose);
    background: linear-gradient(90deg, rgba(244, 63, 94, 0.12) 0%, rgba(15, 23, 42, 0.92) 45%);
}
.pred-card-neutral {
    border-left: 5px solid var(--accent-blue);
    background: linear-gradient(90deg, rgba(59, 130, 246, 0.12) 0%, rgba(15, 23, 42, 0.92) 45%);
}
.pred-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
}
.pred-model-tag {
    font-size: 12px;
    font-weight: 700;
    color: #93c5fd !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.pred-latency {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(34, 211, 238, 0.18);
    color: #67e8f9 !important;
    border: 1px solid rgba(34, 211, 238, 0.45);
}
.pred-label {
    font-size: 20px;
    font-weight: 800;
    color: #ffffff !important;
    letter-spacing: -0.3px;
    margin: 2px 0 4px 0;
}
.pred-meta {
    font-size: 12.5px;
    color: #e2e8f0 !important;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
}
.conf-bar-bg {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.22);
    margin-top: 10px;
    overflow: hidden;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #3b82f6, #22d3ee);
}
.conf-bar-fill-ok {
    background: linear-gradient(90deg, #10b981, #34d399);
}
.conf-bar-fill-err {
    background: linear-gradient(90deg, #f43f5e, #fb7185);
}

/* KPI Mobile Tiles */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 18px;
}
@media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-tile {
    background: linear-gradient(145deg, rgba(22, 34, 61, 0.92), rgba(15, 23, 42, 0.95));
    border: 1px solid rgba(96, 165, 250, 0.28);
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
}
.kpi-label {
    font-size: 12px;
    font-weight: 700;
    color: #93c5fd !important;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 24px;
    font-weight: 800;
    color: #ffffff !important;
    letter-spacing: -0.5px;
    line-height: 1.1;
}
.kpi-delta {
    display: inline-block;
    margin-top: 6px;
    font-size: 11.5px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
}
.delta-pos { background: rgba(16, 185, 129, 0.22); color: #6ee7b7 !important; }
.delta-neg { background: rgba(244, 63, 94, 0.22); color: #fda4af !important; }
.delta-neu { background: rgba(59, 130, 246, 0.22); color: #93c5fd !important; }

/* ADAS HUD Cockpit Card */
.adas-hud {
    background: linear-gradient(145deg, #0e1a36 0%, #16264d 100%);
    border: 1px solid rgba(34, 211, 238, 0.45);
    border-radius: 20px;
    padding: 20px 22px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.08);
}
.adas-hud-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    color: #67e8f9 !important;
    border-bottom: 1px solid rgba(34, 211, 238, 0.25);
    padding-bottom: 10px;
    margin-bottom: 14px;
}
.adas-action-box {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    padding: 14px 16px;
    margin-top: 12px;
}
.adas-priority-high { border-left: 4px solid #f43f5e; }
.adas-priority-med  { border-left: 4px solid #f59e0b; }
.adas-priority-low  { border-left: 4px solid #10b981; }

/* Theory & Formula Callout */
.theory-card {
    background: rgba(30, 41, 75, 0.78);
    border: 1px solid rgba(129, 140, 248, 0.42);
    border-left: 4px solid #818cf8;
    border-radius: 14px;
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 13.5px;
    line-height: 1.6;
    color: #f1f5f9 !important;
}
.formula-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    background: #0f172a;
    color: #c7d2fe !important;
    padding: 6px 12px;
    border-radius: 8px;
    border: 1px solid rgba(129, 140, 248, 0.45);
    display: inline-block;
    margin-top: 6px;
}

/* Encyclopedia Sign Card */
.sign-wiki-card {
    background: rgba(20, 31, 56, 0.88);
    border: 1px solid rgba(96, 165, 250, 0.22);
    border-radius: 16px;
    padding: 14px 16px;
    margin-bottom: 10px;
    transition: border-color 0.2s ease;
}
.sign-wiki-card:hover {
    border-color: rgba(96, 165, 250, 0.55);
}

/* Buttons & Inputs Polish */
.stButton > button {
    border-radius: 12px !important;
    font-weight: 700 !important;
    border: 1px solid #93c5fd !important;
    background: linear-gradient(135deg, #2563eb, #7c3aed) !important;
    color: #ffffff !important;
    padding: 0.5rem 1.1rem !important;
    transition: all 0.16s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.45) !important;
}
.stDownloadButton > button {
    border-radius: 12px !important;
    font-weight: 700 !important;
    background: linear-gradient(135deg, #059669, #10b981) !important;
    color: #ffffff !important;
    border: 1px solid #6ee7b7 !important;
}
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, #047857, #059669) !important;
}

/* Streamlit Tabs Polish — PASİF VE AKTİF SEKMELER %100 OKUNABİLİR */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(20, 31, 56, 0.92) !important;
    padding: 6px;
    border-radius: 14px;
    border: 1px solid rgba(96, 165, 250, 0.28);
}
.stTabs [data-baseweb="tab"] {
    background: rgba(30, 41, 70, 0.65) !important;
    border-radius: 10px !important;
    padding: 9px 16px !important;
    color: #e2e8f0 !important;
    font-weight: 700 !important;
    font-size: 13px !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
}
.stTabs [data-baseweb="tab"] * {
    color: #e2e8f0 !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2563eb, #7c3aed) !important;
    color: #ffffff !important;
    border-color: #93c5fd !important;
    box-shadow: 0 4px 16px rgba(59, 130, 246, 0.45) !important;
}
.stTabs [aria-selected="true"] * {
    color: #ffffff !important;
}

/* Metric widget polish */
div[data-testid="stMetric"] {
    background: rgba(20, 31, 56, 0.88);
    border: 1px solid rgba(96, 165, 250, 0.25);
    border-radius: 14px;
    padding: 12px 14px;
}
div[data-testid="stMetricLabel"] p {
    font-size: 12px !important;
    color: #93c5fd !important;
    font-weight: 700 !important;
}
div[data-testid="stMetricValue"] {
    font-size: 22px !important;
    font-weight: 800 !important;
    color: #ffffff !important;
}

/* Image captions */
div[data-testid="stImage"] figcaption {
    font-size: 12.5px !important;
    font-weight: 700 !important;
    color: #e2e8f0 !important;
    margin-top: 6px !important;
}

/* Dataframe border */
div[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgba(96, 165, 250, 0.28);
}
/* st.success, st.info, st.warning, st.error kutularını koyu ve okunabilir yap */
div[data-testid="stAlert"],
div[data-testid="stAlertContainer"],
div[data-baseweb="notification"] {
    background-color: rgba(16, 185, 129, 0.20) !important;
    border: 1px solid rgba(52, 211, 153, 0.55) !important;
    border-radius: 14px !important;
    color: #ffffff !important;
}
div[data-testid="stAlert"] *,
div[data-testid="stAlertContainer"] *,
div[data-baseweb="notification"] * {
    color: #ffffff !important;
}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)

# ==============================================================================
# 3. 43 SINIFLIK GTSRB TRAFİK LEVHASI ANSİKLOPEDİSİ & ADAS SÜRÜŞ BİLGİ TABANI
# ==============================================================================
SIGN_ENCYCLOPEDIA = {
    0: {
        "name": "Hız Sınırı (20 km/s)",
        "group": "Yasaklama / Hız",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Beyaz Zemin",
        "priority": "Yüksek",
        "speed_limit": 20,
        "rule": "Azami hız 20 km/s ile sınırlandırılmıştır. Genellikle okul önleri, dar sokaklar veya yoğun yaya bölgelerinde bulunur.",
        "adas_action": "Hızı derhal 20 km/s altına düşürün; yaya geçişine karşı freni hazır tutun.",
        "cv_note": "Küçük '20' rakamı düşük çözünürlükte '30' veya '50' ile karışabilir; Unsharp Masking okunabilirliği artırır.",
    },
    1: {
        "name": "Hız Sınırı (30 km/s)",
        "group": "Yasaklama / Hız",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Beyaz Zemin",
        "priority": "Yüksek",
        "speed_limit": 30,
        "rule": "Azami hız 30 km/s. Yerleşim içi sakinleştirilmiş trafik bölgelerinde zorunludur.",
        "adas_action": "Hız sabitleyiciyi 30 km/s seviyesine çekin ve takip mesafesini koruyun.",
        "cv_note": "GTSRB veri setinde örnek sayısı yüksek sınıflardandır; CLAHE gölgeli ortamlarda '3' kıvrımını netleştirir.",
    },
    2: {
        "name": "Hız Sınırı (50 km/s)",
        "group": "Yasaklama / Hız",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Beyaz Zemin",
        "priority": "Yüksek",
        "speed_limit": 50,
        "rule": "Şehir içi standart azami hız sınırı olan 50 km/s geçerlidir.",
        "adas_action": "Şehir içi sürüş moduna geçin, hızı 50 km/s sınırında tutun.",
        "cv_note": "En yaygın şehir içi levhadır; hareket bulanıklığında '50' ile '60' veya '80' arasında geçiş riski oluşur.",
    },
    3: {
        "name": "Hız Sınırı (60 km/s)",
        "group": "Yasaklama / Hız",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Beyaz Zemin",
        "priority": "Orta",
        "speed_limit": 60,
        "rule": "Azami hız 60 km/s ile sınırlandırılmıştır. Çevre yolu bağlantıları ve ana arterlerde görülür.",
        "adas_action": "Hızı 60 km/s sınırına uyarlayın.",
        "cv_note": "'6' ve '8' rakamlarının kapalı döngüleri yüksek gürültüde benzer özellik vektörü üretir.",
    },
    4: {
        "name": "Hız Sınırı (70 km/s)",
        "group": "Yasaklama / Hız",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Beyaz Zemin",
        "priority": "Orta",
        "speed_limit": 70,
        "rule": "Bölünmüş yollar ve şehir dışı yaklaşım kesimlerinde azami 70 km/s hız kuralı.",
        "adas_action": "Hızı 70 km/s ile sınırlayın ve kavşak yaklaşımlarını izleyin.",
        "cv_note": "'7' rakamının diyagonal çizgisi Sobel/Canny kenar analizinde belirgin imza bırakır.",
    },
    5: {
        "name": "Hız Sınırı (80 km/s)",
        "group": "Yasaklama / Hız",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Beyaz Zemin",
        "priority": "Orta",
        "speed_limit": 80,
        "rule": "Azami hız 80 km/s. Otoyol tünelleri, viyadükler ve çalışma yaklaşımlarında sıkça kullanılır.",
        "adas_action": "Hızı 80 km/s altında sabit tutun.",
        "cv_note": "Test setinde 120 km/s levhası aşırı bulanıklıkta en çok 80 km/s ile karışmaktadır.",
    },
    6: {
        "name": "80 Hız Sınırı Sonu",
        "group": "Kısıtlama Sonu",
        "shape": "Daire",
        "color": "Gri / Beyaz Zemin, Çapraz Çizgiler",
        "priority": "Düşük",
        "speed_limit": None,
        "rule": "Daha önce konulmuş 80 km/s hız sınırı sona ermiştir; yolun genel hız kuralları geçerlidir.",
        "adas_action": "80 km/s kısıtlamasını kaldırın, yolun varsayılan hız limitine dönün.",
        "cv_note": "Renksiz (akromatik) olduğu için HSV renk maskesi yerine kenar ve doku analizi gerekir.",
    },
    7: {
        "name": "Hız Sınırı (100 km/s)",
        "group": "Yasaklama / Hız",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Beyaz Zemin",
        "priority": "Orta",
        "speed_limit": 100,
        "rule": "Azami hız 100 km/s. Bölünmüş devlet yolları ve otoyol kesimlerinde geçerlidir.",
        "adas_action": "Otoyol seyir hızını 100 km/s ile sınırlandırın.",
        "cv_note": "Üç basamaklı metin alanı daraldığı için uzak mesafede (14x14) detay kaybı hızlı yaşanır.",
    },
    8: {
        "name": "Hız Sınırı (120 km/s)",
        "group": "Yasaklama / Hız",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Beyaz Zemin",
        "priority": "Orta",
        "speed_limit": 120,
        "rule": "Otoyol azami hız sınırı 120 km/s.",
        "adas_action": "Seyir hızını 120 km/s üstüne çıkarmayın; şerit takibini aktif tutun.",
        "cv_note": "Özel CNN testinde en sık 80 km/s ile karışan (21 kez) zorlu üç basamaklı sınıftır.",
    },
    9: {
        "name": "Sollama Yasak",
        "group": "Yasaklama / Kısıtlama",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Siyah-Kırmızı Araç Sembolü",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "Motorlu taşıtların önündeki aracı geçmesi (sollaması) yasaktır.",
        "adas_action": "Şerit değiştirme ve sollama manevrasını engelleyin, şeritte kalın.",
        "cv_note": "Kırmızı ve siyah çift araç figürü yüksek kontrastlıdır; her iki modelde de >%99 F1 elde eder.",
    },
    10: {
        "name": "Kamyon Sollama Yasak",
        "group": "Yasaklama / Kısıtlama",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Kırmızı Kamyon + Siyah Otomobil",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "3.5 ton üzeri ağır ticari araçların diğer araçları sollaması yasaktır.",
        "adas_action": "Ağır vasıta modundaysanız sağ şeritte kalın ve sollamayın.",
        "cv_note": "Sol taraftaki kamyon silüetinin dikdörtgen yapısı Sınıf 9'dan ayrımını sağlar.",
    },
    11: {
        "name": "Ana Yol - Tali Yol Kavşağı",
        "group": "Tehlike / Öncelik",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Siyah Ok Sembolü",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "İleride sağdan ve soldan tali yolların birleştiği kavşakta geçiş önceliği sizdedir.",
        "adas_action": "Geçiş önceliği sizde olsa da kavşak girişlerini tarayarak temkinli ilerleyin.",
        "cv_note": "Dik üçgen form ve kalın dikey ok geometrisi kontur tespitinde çok belirgindir.",
    },
    12: {
        "name": "Ana Yol",
        "group": "Öncelik / Kavşak",
        "shape": "Eşkenar Dörtgen (Baklava)",
        "color": "Sarı İç / Beyaz-Siyah Çerçeve",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Bulunduğunuz yol ana yoldur; tali yollardan gelen araçlar size yol vermek zorundadır.",
        "adas_action": "Ana yol önceliği aktif. Kavşaklarda akışı koruyun.",
        "cv_note": "Baklava şekli ve parlak sarı merkez sayesinde YOLO11n-cls'de %99.86 F1 ile en kolay sınıflardandır.",
    },
    13: {
        "name": "Yol Ver",
        "group": "Öncelik / Kavşak",
        "shape": "Ters Üçgen",
        "color": "Kırmızı Çerçeve / Beyaz İç",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "Kavşaktaki ana yoldan gelen araçlara geçiş önceliği tanıyın; gerekirse durun.",
        "adas_action": "Yavaşlayın, ana yol trafiğini kontrol edin ve geçiş hakkı verin.",
        "cv_note": "Ters üçgen şekli dünyada benzersizdir; ağır bulanıklıkta bile şekil bilgisinden tanınır.",
    },
    14: {
        "name": "DUR (STOP)",
        "group": "Öncelik / Kavşak",
        "shape": "Sekizgen",
        "color": "Kırmızı Zemin / Beyaz Yazı",
        "priority": "Kritik",
        "speed_limit": 0,
        "rule": "Durma çizgisinde veya kavşak girişinde aracın tam olarak durması zorunludur.",
        "adas_action": "KRİTİK UYARI: Tam duruş yapın, tüm yönleri kontrol etmeden hareket etmeyin.",
        "cv_note": "Sekizgen geometri ve tam kırmızı dolgu sayesinde Özel CNN'de %100.00 F1 skoruna ulaşmıştır.",
    },
    15: {
        "name": "Taşıt Trafiğine Kapalı",
        "group": "Yasaklama / Kısıtlama",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Boş Beyaz İç",
        "priority": "Kritik",
        "speed_limit": None,
        "rule": "Her iki yönden de tüm taşıtların girişine kapalı yoldur.",
        "adas_action": "Bu yola girmeyin; alternatif rota planlayın.",
        "cv_note": "İç detay içermeyen sade halka formu sayesinde %99.7+ doğrulukla tanınır.",
    },
    16: {
        "name": "Kamyon Giremez",
        "group": "Yasaklama / Kısıtlama",
        "shape": "Daire",
        "color": "Kırmızı Çerçeve / Siyah Kamyon",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Yük taşıyan ağır vasıtaların bu kesime girmesi yasaktır.",
        "adas_action": "Ticari ağır vasıta profilindeyseniz rotayı güncelleyin.",
        "cv_note": "Merkezdeki siyah kamyon kütlesi Otsu eşiklemede net biçimde ayrışır.",
    },
    17: {
        "name": "Girişi Olmayan Yol",
        "group": "Yasaklama / Kısıtlama",
        "shape": "Daire",
        "color": "Kırmızı Zemin / Yatay Beyaz Şerit",
        "priority": "Kritik",
        "speed_limit": None,
        "rule": "Tek yönlü yolun ters istikametidir; kesinlikle giriş yapılamaz.",
        "adas_action": "KRİTİK: Ters yön uyarısı! Bu caddeye kesinlikle girmeyin.",
        "cv_note": "Yatay yüksek kontrastlı beyaz şerit Sobel Y gradyanında maksimum yanıt verir.",
    },
    18: {
        "name": "Dikkat (Genel Tehlike)",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Siyah Ünlem",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "Özel bir işaretle belirtilmeyen yol tehlikesi uyarısıdır.",
        "adas_action": "Hızı azaltın, yol yüzeyini ve çevreyi dikkatle izleyin.",
        "cv_note": "Dikey ünlem işareti, Trafik Işıkları (Sınıf 26) ile düşük çözünürlükte benzerlik gösterebilir.",
    },
    19: {
        "name": "Sola Tehlikeli Viraj",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Sola Kıvrılan Ok",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "İleride sola doğru keskin ve tehlikeli bir viraj bulunmaktadır.",
        "adas_action": "Viraj öncesi hızı düşürün, şerit içinde kalarak sola dönüşe hazırlanın.",
        "cv_note": "YOLO'daki fliplr=0.5 nedeniyle Sağa Viraj (Sınıf 20) ile sıkça karışmıştır (ayna hatası).",
    },
    20: {
        "name": "Sağa Tehlikeli Viraj",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Sağa Kıvrılan Ok",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "İleride sağa doğru keskin ve tehlikeli bir viraj bulunmaktadır.",
        "adas_action": "Hızı düşürün, savrulmaya karşı sağ viraj açısını hazırlayın.",
        "cv_note": "Yatay çevirme yapılmayan Özel CNN'de yön ayrımı çok daha yüksek doğrulukla korunmuştur.",
    },
    21: {
        "name": "Tehlikeli Virajlar (Çift)",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / S-Kıvrım",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "İleride birbiri ardına gelen tehlikeli virajlar serisi vardır.",
        "adas_action": "Hızı güvenli seviyeye çekin, sollama yapmayın.",
        "cv_note": "Özel CNN modelinde %100 F1 başarısı gösteren güçlü sınıflardandır.",
    },
    22: {
        "name": "Kasisli Yol",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Çift Tümsek",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Yol yüzeyinde engebe, kasis veya bozulma bulunmaktadır.",
        "adas_action": "Süspansiyon ve kontrol güvenliği için hızı azaltın.",
        "cv_note": "Alt bölgedeki çift tümsek eğrisi morfolojik açma/kapama ile belirginleşir.",
    },
    23: {
        "name": "Kaygan Yol",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Kayan Araç",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "Yağmur, buz, yağ veya zemin yapısı nedeniyle yol kayganlaşabilir.",
        "adas_action": "Ani fren ve sert direksiyon hareketlerinden kaçının; takip mesafesini artırın.",
        "cv_note": "İnce lastik izi kıvrımları yüksek gürültüde viraj levhalarına benzeyebilir.",
    },
    24: {
        "name": "Sağdan Daralan Yol",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Daralan Çizgiler",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Yol kaplaması ileride sağ taraftan daralmaktadır.",
        "adas_action": "Sağ şeritten birleşecek araçlara dikkat edin, şerit konumunu ayarlayın.",
        "cv_note": "Asimetrik çizgi yapısı nedeniyle yatay flip uygulanmaması gerekir.",
    },
    25: {
        "name": "Yol Çalışması",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Çalışan İşçi Figürü",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "İleride yol bakım, onarım veya inşaat çalışması vardır.",
        "adas_action": "Hızı düşürün, geçici şerit yönlendirmelerine ve görevlilere dikkat edin.",
        "cv_note": "Karmaşık iç figür yapısı nedeniyle CLAHE + keskinleştirme tanımayı destekler.",
    },
    26: {
        "name": "Trafik Işıkları",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Kırmızı-Sarı-Yeşil Işık",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "İleride ışıklı trafik işaret cihazı ile kontrollü kavşak vardır.",
        "adas_action": "Kırmızı ışık olasılığına karşı hızı kontrollü düşürün.",
        "cv_note": "İçindeki renkli üç nokta, gri tonlamada kaybolur; bu yüzden RGB/LAB uzayı kritiktir.",
    },
    27: {
        "name": "Yaya Geçidi",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Yürüyen Yaya",
        "priority": "Kritik",
        "speed_limit": None,
        "rule": "İleride yaya geçidi vardır; geçiş hakkı yayalara aittir.",
        "adas_action": "KRİTİK: Yavaşlayın, kaldırım kenarındaki yayaları tarayın ve durmaya hazır olun.",
        "cv_note": "GTSRB'de az örnekli zorlu sınıflardandır; Okul Geçidi (28) ile görsel benzerliği yüksektir.",
    },
    28: {
        "name": "Okul Geçidi",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / İki Çocuk Figürü",
        "priority": "Kritik",
        "speed_limit": 30,
        "rule": "Okul bölgesi ve öğrenci geçidi uyarısıdır.",
        "adas_action": "KRİTİK: Hızı 30 km/s altına düşürün, ani yola çıkabilecek çocuklara karşı tetikte olun.",
        "cv_note": "İki figür arasındaki boşluklar bulanıklıkta tek lekeye dönüşebilir.",
    },
    29: {
        "name": "Bisiklet Geçebilir",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Bisiklet Sembolü",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "Bisiklet yolu kesişimi veya bisiklet trafiği yoğunluğu uyarısı.",
        "adas_action": "Sağ kenar ve kör noktaları kontrol edin; bisikletlilere güvenli mesafe bırakın.",
        "cv_note": "İnce bisiklet tekerlek çizgileri ağır Median Blur uygulandığında silinebilir.",
    },
    30: {
        "name": "Buzlanma / Kar Tehlikesi",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Kar Tanesi",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "Düşük sıcaklık nedeniyle yolda buzlanma veya kar birikintisi olabilir.",
        "adas_action": "Kış sürüş moduna geçin, hızı düşürün, ani fren yapmayın.",
        "cv_note": "İnce yıldız/kar tanesi deseni yüksek frekanslı kenar enerjisi taşır.",
    },
    31: {
        "name": "Vahşi Hayvan Geçebilir",
        "group": "Tehlike Uyarı",
        "shape": "Üçgen",
        "color": "Kırmızı Çerçeve / Zıplayan Geyik",
        "priority": "Yüksek",
        "speed_limit": None,
        "rule": "Ormanlık veya kırsal alanda yola aniden vahşi hayvan çıkabilir.",
        "adas_action": "Özellikle gece sürüşünde yol kenarlarını tarayın, hızı azaltın.",
        "cv_note": "Geyik silüeti belirgin bir dış kontura sahiptir.",
    },
    32: {
        "name": "Tüm Yasakların Sonu",
        "group": "Kısıtlama Sonu",
        "shape": "Daire",
        "color": "Beyaz Zemin / Siyah Çapraz Çizgiler",
        "priority": "Düşük",
        "speed_limit": None,
        "rule": "Daha önce konulan tüm hız ve sollama yasakları sona ermiştir.",
        "adas_action": "Önceki geçici kısıtlamaları sıfırlayın.",
        "cv_note": "YOLO11n-cls testinde %100.00 F1 skoruna ulaşan en net sınıftır.",
    },
    33: {
        "name": "İleri ve Sağa Mecburi",
        "group": "Mecburi Yön",
        "shape": "Daire",
        "color": "Mavi Zemin / Beyaz Ok",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Kavşakta yalnızca sağa mecburi dönüş yönünü belirtir.",
        "adas_action": "Sağ şeride yerleşin ve sağa dönüş manevrasını hazırlayın.",
        "cv_note": "Mavi zemin HSV mavi maskesiyle çok temiz ayrışır; YOLO'da fliplr yüzünden 34 ile karıştı.",
    },
    34: {
        "name": "İleri ve Sola Mecburi",
        "group": "Mecburi Yön",
        "shape": "Daire",
        "color": "Mavi Zemin / Beyaz Ok",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Kavşakta yalnızca sola mecburi dönüş yönünü belirtir.",
        "adas_action": "Sol şeride yerleşin ve sola dönüş için sinyal verin.",
        "cv_note": "Özel CNN'de %100 F1 ile kusursuz ayrıştırılmıştır.",
    },
    35: {
        "name": "İleri Mecburi Yön",
        "group": "Mecburi Yön",
        "shape": "Daire",
        "color": "Mavi Zemin / Yukarı Beyaz Ok",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Kavşakta sağa veya sola dönülmeden yalnızca düz devam edilmelidir.",
        "adas_action": "Dönüş yapmadan düz şeritte ilerleyin.",
        "cv_note": "Simetrik dikey ok olduğu için yatay çevirmeden etkilenmez.",
    },
    36: {
        "name": "İleri veya Sağa Mecburi",
        "group": "Mecburi Yön",
        "shape": "Daire",
        "color": "Mavi Zemin / Çift Yönlü Ok",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Yalnızca düz devam edilebilir veya sağa dönülebilir; sola dönüş yasaktır.",
        "adas_action": "Sola dönüşü engelleyin; düz veya sağ rotayı izleyin.",
        "cv_note": "YOLO'da fliplr=0.5 etkisiyle Sınıf 37 ile yüksek oranda karışmıştır.",
    },
    37: {
        "name": "İleri veya Sola Mecburi",
        "group": "Mecburi Yön",
        "shape": "Daire",
        "color": "Mavi Zemin / Çift Yönlü Ok",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Yalnızca düz devam edilebilir veya sola dönülebilir; sağa dönüş yasaktır.",
        "adas_action": "Sağa dönüşü engelleyin; düz veya sol rotayı izleyin.",
        "cv_note": "YOLO11n-cls testinde en düşük F1 (%46.02) alan sınıftır (fliplr hatasının en net kanıtı).",
    },
    38: {
        "name": "Sağdan Gidiniz",
        "group": "Mecburi Yön",
        "shape": "Daire",
        "color": "Mavi Zemin / Sağ Alt Ok",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Refüj, ada veya engelin sağ tarafından geçilmesi zorunludur.",
        "adas_action": "Engelin sağından geçecek şekilde şerit konumunu koruyun.",
        "cv_note": "GTSRB'nin en büyük sınıflarından biridir; yüksek parlama altında bile mavi tonu korunur.",
    },
    39: {
        "name": "Soldan Gidiniz",
        "group": "Mecburi Yön",
        "shape": "Daire",
        "color": "Mavi Zemin / Sol Alt Ok",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Refüj, ada veya engelin sol tarafından geçilmesi zorunludur.",
        "adas_action": "Engelin solundan geçecek şekilde yönelin.",
        "cv_note": "YOLO'da en sık karıştırılan çift (47 kez Sağdan Gidiniz olarak tahmin edildi).",
    },
    40: {
        "name": "Ada Etrafında Dönüş (Dönel Kavşak)",
        "group": "Mecburi Yön",
        "shape": "Daire",
        "color": "Mavi Zemin / Dairesel 3 Ok",
        "priority": "Orta",
        "speed_limit": None,
        "rule": "Dönel kavşak içerisindeki akış yönüne uyunuz; kavşak içi araçlara öncelik veriniz.",
        "adas_action": "Yavaşlayın, ada içi trafiği kontrol ederek kavşağa katılın.",
        "cv_note": "Üçlü dairesel ok deseni SIFT anahtar noktası üretiminde zengin özellik verir.",
    },
    41: {
        "name": "Sollama Yasağı Sonu",
        "group": "Kısıtlama Sonu",
        "shape": "Daire",
        "color": "Beyaz Zemin / Gri Araç + Çapraz Çizgi",
        "priority": "Düşük",
        "speed_limit": None,
        "rule": "Önceki sollama yasağı sona ermiştir; yol müsaitse güvenli sollama yapılabilir.",
        "adas_action": "Sollama kısıtlamasını kaldırın.",
        "cv_note": "Düşük kontrastlı gri çizgiler nedeniyle Özel CNN'de en zorlanılan (%84.03 F1) sınıftır.",
    },
    42: {
        "name": "Kamyon Sollama Yasağı Sonu",
        "group": "Kısıtlama Sonu",
        "shape": "Daire",
        "color": "Beyaz Zemin / Gri Kamyon + Çapraz Çizgi",
        "priority": "Düşük",
        "speed_limit": None,
        "rule": "Ağır vasıtalar için uygulanan sollama yasağı sona ermiştir.",
        "adas_action": "Ağır vasıta sollama kısıtlamasını kaldırın.",
        "cv_note": "Sınıf 41 ile yüksek görsel benzerlik taşır; CLAHE gri ton farklarını belirginleştirir.",
    },
}

# ==============================================================================
# 4. EK GÖRÜNTÜ İŞLEME, RENK UZAYI VE GEOMETRİK ANALİZ MOTORU
# ==============================================================================
def apply_gamma_correction(img_bgr, gamma=1.0):
    """Doğrusal olmayan parlaklık düzeltmesi (Gamma < 1 aydınlatır, > 1 koyulaştırır)."""
    g = max(gamma, 0.05)
    table = np.array([((i / 255.0) ** g) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img_bgr, table)


def apply_gray_world_wb(img_bgr):
    """Gray-World algoritması ile otomatik beyaz dengesi (renk kayması düzeltme)."""
    img_f = img_bgr.astype(np.float32)
    avg_b, avg_g, avg_r = np.mean(img_f[:, :, 0]), np.mean(img_f[:, :, 1]), np.mean(img_f[:, :, 2])
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    img_f[:, :, 0] *= avg_gray / (avg_b + 1e-5)
    img_f[:, :, 1] *= avg_gray / (avg_g + 1e-5)
    img_f[:, :, 2] *= avg_gray / (avg_r + 1e-5)
    return np.clip(img_f, 0, 255).astype(np.uint8)


def apply_night_rain_degradation(img_bgr):
    """Gece (-%70 parlaklık) + Yağmur çizgileri + Hareket bulanıklığı kabus senaryosu."""
    out = np.clip(img_bgr.astype(np.float32) * 0.30, 0, 255).astype(np.uint8)
    h, w = out.shape[:2]
    rng = np.random.RandomState(42)
    for _ in range(18):
        x = rng.randint(0, max(1, w))
        y = rng.randint(0, max(1, h))
        cv2.line(out, (x, y), (x + 2, y + 8), (185, 185, 185), 1)
    k = np.zeros((5, 5), dtype=np.float32)
    k[2, :] = 1.0 / 5.0
    return cv2.filter2D(out, -1, k)


def apply_lowres_degradation(img_bgr, size=14):
    """Uzak mesafe düşük çözünürlük simülasyonu."""
    h, w = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def apply_neon_edge_art(img_bgr):
    """Neon Kenar (Cyberpunk) sanatsal filtre — Canny kenarlarını renkli parıltıyla birleştirir."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 120)
    edges_dilated = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    glow = cv2.GaussianBlur(edges_dilated, (9, 9), 0)
    canvas = np.zeros_like(img_bgr)
    canvas[:, :, 0] = np.clip(glow * 1.4, 0, 255)   # Mavi/Cyan parıltı
    canvas[:, :, 1] = np.clip(edges_dilated * 0.9 + glow * 0.8, 0, 255)
    canvas[:, :, 2] = np.clip(edges_dilated * 0.3, 0, 255)
    dark_orig = (img_bgr.astype(np.float32) * 0.25).astype(np.uint8)
    return cv2.add(dark_orig, canvas)


def apply_cartoon_effect(img_bgr):
    """Bilateral + Adaptive Threshold ile çizgi roman (Cartoon) efekti."""
    color = cv2.bilateralFilter(img_bgr, d=9, sigmaColor=200, sigmaSpace=200)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
    return cv2.bitwise_and(color, color, mask=edges)


def extract_color_space_channels(img_bgr, space="HSV"):
    """Seçilen renk uzayının (RGB, HSV, LAB, YCrCb) 3 kanalını ayrı ayrı görselleştirir."""
    if space == "RGB":
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        c1, c2, c3 = cv2.split(rgb)
        names = ("R — Kırmızı Kanal", "G — Yeşil Kanal", "B — Mavi Kanal")
    elif space == "HSV":
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        c1, c2, c3 = cv2.split(hsv)
        names = ("H — Renk Tonu (Hue)", "S — Doygunluk (Saturation)", "V — Parlaklık (Value)")
    elif space == "LAB":
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        c1, c2, c3 = cv2.split(lab)
        names = ("L — Parlaklık (CLAHE Kanalı)", "A — Yeşil↔Kırmızı Ekseni", "B — Mavi↔Sarı Ekseni")
    else:
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        c1, c2, c3 = cv2.split(ycrcb)
        names = ("Y — Lüminans (Parlaklık)", "Cr — Kırmızı Farkı", "Cb — Mavi Farkı")

    return {
        "Orijinal Görüntü": img_bgr.copy(),
        names[0]: cv2.cvtColor(c1, cv2.COLOR_GRAY2BGR),
        names[1]: cv2.cvtColor(c2, cv2.COLOR_GRAY2BGR),
        names[2]: cv2.cvtColor(c3, cv2.COLOR_GRAY2BGR),
    }


def analyze_sign_geometry_and_colors(img_bgr):
    """
    Trafik levhasına özgü renk imzası (Kırmızı, Mavi, Sarı oranı) ve
    baskın geometrik şekil (Üçgen, Daire, Sekizgen, Dörtgen) analizi yapar.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    total_px = float(img_bgr.shape[0] * img_bgr.shape[1] + 1e-5)

    r1 = cv2.inRange(hsv, np.array([0, 65, 45]), np.array([12, 255, 255]))
    r2 = cv2.inRange(hsv, np.array([162, 65, 45]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(r1, r2)
    blue_mask = cv2.inRange(hsv, np.array([98, 70, 45]), np.array([135, 255, 255]))
    yellow_mask = cv2.inRange(hsv, np.array([16, 75, 65]), np.array([38, 255, 255]))

    red_pct = float(np.count_nonzero(red_mask) / total_px * 100.0)
    blue_pct = float(np.count_nonzero(blue_mask) / total_px * 100.0)
    yellow_pct = float(np.count_nonzero(yellow_mask) / total_px * 100.0)

    # Baskın şekil tahmini (en büyük dış kontur yaklaşımı)
    combined = cv2.bitwise_or(cv2.bitwise_or(red_mask, blue_mask), yellow_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    shape_guess = "Belirsiz / Düşük Kontrast"
    vertices = 0
    circularity = 0.0
    annotated = img_bgr.copy()

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        peri = cv2.arcLength(largest, True)
        if peri > 0 and area > total_px * 0.03:
            approx = cv2.approxPolyDP(largest, 0.035 * peri, True)
            vertices = len(approx)
            circularity = float(4 * math.pi * area / (peri * peri + 1e-6))
            cv2.drawContours(annotated, [approx], -1, (0, 255, 255), 2)

            if vertices == 3:
                shape_guess = "Üçgen (Tehlike / Yol Ver)"
            elif vertices == 4:
                shape_guess = "Dörtgen / Baklava (Ana Yol / Bilgi)"
            elif 7 <= vertices <= 9 and circularity > 0.72:
                shape_guess = "Sekizgen / Daire (DUR / Yasak)"
            elif circularity > 0.70 or vertices >= 6:
                shape_guess = "Daire (Hız / Yasak / Mecburi Yön)"
            else:
                shape_guess = f"Çokgen ({vertices} Köşe)"

    # Baskın renk ailesi
    if max(red_pct, blue_pct, yellow_pct) < 3.0:
        dom_color = "Akromatik (Beyaz / Gri / Siyah)"
    elif red_pct >= blue_pct and red_pct >= yellow_pct:
        dom_color = "Kırmızı Baskın (Yasak / Tehlike)"
    elif blue_pct >= red_pct and blue_pct >= yellow_pct:
        dom_color = "Mavi Baskın (Mecburi Yön)"
    else:
        dom_color = "Sarı Baskın (Ana Yol / Öncelik)"

    return {
        "red_pct": red_pct,
        "blue_pct": blue_pct,
        "yellow_pct": yellow_pct,
        "dominant_color": dom_color,
        "shape_guess": shape_guess,
        "vertices": vertices,
        "circularity": circularity,
        "annotated_bgr": annotated,
        "color_mask_bgr": cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR),
    }


def run_custom_pipeline_step(img_bgr, step_name, params):
    """Özel Boru Hattı (Pipeline Studio) için tek bir adımı uygular."""
    if step_name == "Yok (Atla)":
        return img_bgr.copy()
    elif step_name == "Median Blur (Tuz-Biber Temizle)":
        return apply_blur(img_bgr, "Median Blur", ksize=params.get("k", 3))
    elif step_name == "Gaussian Blur (Yumuşat)":
        return apply_blur(img_bgr, "Gaussian Blur", ksize=params.get("k", 3))
    elif step_name == "Bilateral Filter (Kenar Koru)":
        return apply_blur(img_bgr, "Bilateral Filter", ksize=params.get("k", 5))
    elif step_name == "LAB CLAHE (Yerel Kontrast)":
        return apply_clahe_lab(img_bgr, clip_limit=params.get("clip", 2.5), tile_size=8)
    elif step_name == "Global Histogram Eşitleme":
        return apply_hist_equalization(img_bgr)
    elif step_name == "Gamma Düzeltme (Aydınlat)":
        return apply_gamma_correction(img_bgr, gamma=params.get("gamma", 0.65))
    elif step_name == "Otomatik Beyaz Dengesi (Gray-World)":
        return apply_gray_world_wb(img_bgr)
    elif step_name == "Unsharp Masking (Keskinleştir)":
        return apply_unsharp_mask(img_bgr, strength=params.get("strength", 1.2), ksize=3)
    elif step_name == "Opening + Closing (Morfoloji)":
        return apply_morphology(img_bgr, "Opening + Closing", ksize=3, iterations=1)
    elif step_name == "Otsu Eşikleme (Binary)":
        return apply_threshold(img_bgr, "Otsu")
    elif step_name == "Canny Kenar Haritası":
        return apply_edge_detection(img_bgr, "Canny", 50, 150)
    return img_bgr.copy()

# ==============================================================================
# 5. ÖNBELLEK, GÖRÜNTÜ DÖNÜŞTÜRÜCÜLER VE KOYU TEMALI GRAFİK MOTORU
# ==============================================================================
@st.cache_resource
def get_models():
    return load_cnn_model(), load_yolo_model()


@st.cache_data
def get_gallery():
    return get_sample_gallery()


def bgr_to_rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def load_uploaded_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


def encode_png(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    return buf.tobytes() if ok else b""


def render_image_grid(img_dict, cols_per_row=4):
    """Görüntü sözlüğünü düzenli kartlar halinde ekrana çizer."""
    items = list(img_dict.items())
    for i in range(0, len(items), cols_per_row):
        row_items = items[i:i + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, (title, img) in zip(cols, row_items):
            with col:
                st.image(bgr_to_rgb(img), caption=title, use_container_width=True)


def plot_rgb_gray_histogram(img_bgr):
    """RGB ve Gri tonlama histogramlarını modern koyu tema ile çizer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 2.9))
    fig.patch.set_facecolor("#0b1120")
    for ax in (ax1, ax2):
        ax.set_facecolor("#111c33")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#475569")
        ax.spines["bottom"].set_color("#475569")
        ax.grid(alpha=0.16, color="#94a3b8", linestyle="--")
        ax.set_xlabel("Piksel Yoğunluğu (0–255)", color="#f1f5f9", fontsize=8.5)
        ax.set_ylabel("Frekans", color="#f1f5f9", fontsize=8.5)

    for i, (col, lbl) in enumerate(zip(("#38bdf8", "#34d399", "#fb7185"), ("Mavi (B)", "Yeşil (G)", "Kırmızı (R)"))):
        h = cv2.calcHist([img_bgr], [i], None, [256], [0, 256])
        ax1.plot(h, color=col, label=lbl, linewidth=1.6)
    ax1.set_title("RGB Kanal Dağılımı", color="#ffffff", fontsize=10, fontweight="bold")
    ax1.set_xlim([0, 256])
    ax1.legend(fontsize=7.5, facecolor="#0b1120", edgecolor="#475569", labelcolor="#ffffff")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h_gray = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    ax2.fill_between(range(256), h_gray, color="#818cf8", alpha=0.5)
    ax2.plot(h_gray, color="#c7d2fe", linewidth=1.3)
    ax2.set_title("Gri Tonlama (Parlaklık) Histogramı", color="#ffffff", fontsize=10, fontweight="bold")
    ax2.set_xlim([0, 256])

    plt.tight_layout()
    return fig


def plot_stress_comparison_chart():
    """Özel CNN vs YOLO11n-cls 8 Senaryolu Stres Testi Gruplu Çubuk Grafiği."""
    scenarios = [
        "Orijinal", "Karanlık\n(-%75)", "Parlama\n(Far)", "Hareket\nBlur",
        "Ağır\nGürültü", "Kısmi\nKapanma", "Sert\nDönme", "Uzak\n(14x14)"
    ]
    cnn_vals = [98.0, 95.9, 86.5, 80.9, 66.2, 58.2, 65.2, 76.3]
    yolo_vals = [96.4, 89.7, 85.9, 77.5, 46.3, 69.4, 82.5, 64.4]

    x = np.arange(len(scenarios))
    w = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#111c33")

    b1 = ax.bar(x - w / 2, cnn_vals, width=w, label="Özel CNN (CLAHE)", color="#3b82f6", edgecolor="#93c5fd", linewidth=0.6)
    b2 = ax.bar(x + w / 2, yolo_vals, width=w, label="YOLO11n-cls (Ham)", color="#10b981", edgecolor="#6ee7b7", linewidth=0.6)

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", color="#93c5fd", fontsize=8, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", color="#6ee7b7", fontsize=8, fontweight="bold")

    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, color="#ffffff", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Doğruluk (%)", color="#f1f5f9", fontsize=9.5, fontweight="bold")
    ax.set_title("8 Senaryolu Dayanıklılık (Stres) Testi — Özel CNN vs. YOLO11n-cls", color="#ffffff", fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(axis="y", colors="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.grid(axis="y", alpha=0.18, color="#94a3b8", linestyle="--")
    ax.legend(facecolor="#0b1120", edgecolor="#475569", labelcolor="#ffffff", fontsize=9, loc="upper right")

    plt.tight_layout()
    return fig


def plot_radar_profile_chart():
    """Özel CNN ve YOLO11n-cls'nin 6 temel boyutta Radar (Örümcek Ağı) profili."""
    labels = ["Genel Test", "Gece/Karanlık", "Gürültü\nDirenci", "Uzak Mesafe", "Dönme\nDirenci", "Kapanma\nDirenci"]
    cnn_scores = [98.39, 95.9, 66.2, 76.3, 65.2, 58.2]
    yolo_scores = [95.46, 89.7, 46.3, 64.4, 82.5, 69.4]

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    cnn_scores += cnn_scores[:1]
    yolo_scores += yolo_scores[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.2, 4.6), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#111c33")

    ax.plot(angles, cnn_scores, color="#3b82f6", linewidth=2.2, label="Özel CNN")
    ax.fill(angles, cnn_scores, color="#3b82f6", alpha=0.22)
    ax.plot(angles, yolo_scores, color="#10b981", linewidth=2.2, label="YOLO11n-cls")
    ax.fill(angles, yolo_scores, color="#10b981", alpha=0.18)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, color="#ffffff", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="y", colors="#94a3b8", labelsize=7)
    ax.grid(color="#475569", alpha=0.55)
    ax.spines["polar"].set_color("#475569")
    ax.set_title("Model Yetenek Profili (Radar)", color="#ffffff", fontsize=11, fontweight="bold", pad=16)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), facecolor="#0b1120", edgecolor="#475569", labelcolor="#ffffff", fontsize=8.5)

    plt.tight_layout()
    return fig


def plot_yolo_nightmare_chart():
    """YOLO11n-cls 8 Senaryolu Ekstrem (Kabus) Testi Yatay Çubuk Grafiği."""
    names = [
        "Sert Perspektif",
        "Yoğun Sis (%75)",
        "Bozuk Kamera (JPEG+Renk)",
        "Karanlık (-%85) + ±40°",
        "Gece + Yağmur + Blur",
        "Tuz & Biber (%20)",
        "Ağır Çamur (Çift Engel)",
        "Ekstrem Uzak (8x8)",
    ][::-1]
    vals = [87.6, 55.1, 37.6, 31.6, 29.2, 25.4, 23.1, 21.1][::-1]
    colors = ["#10b981" if v >= 70 else "#f59e0b" if v >= 45 else "#f43f5e" for v in vals]

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#111c33")

    bars = ax.barh(names, vals, color=colors, height=0.62)
    for bar, v in zip(bars, vals):
        ax.text(v + 1.8, bar.get_y() + bar.get_height() / 2, f"%{v:.1f}", va="center", color="#ffffff", fontsize=8.5, fontweight="bold")

    ax.set_xlim(0, 105)
    ax.set_xlabel("Doğruluk (%)", color="#f1f5f9", fontsize=9)
    ax.set_title("YOLO11n-cls Ekstrem (Kabus) Koşullar Testi", color="#ffffff", fontsize=11, fontweight="bold", pad=12)
    ax.tick_params(colors="#ffffff", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.grid(axis="x", alpha=0.18, color="#94a3b8", linestyle="--")

    plt.tight_layout()
    return fig


def plot_live_rescue_chart(df_rescue):
    """Tek Tıkla 6 Senaryo Canlı Kurtarma Testi sonuç grafiği."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#111c33")

    x = np.arange(len(df_rescue))
    w = 0.2
    ax.bar(x - 1.5 * w, df_rescue["CNN Ham (%)"], width=w, label="CNN (Ham)", color="#64748b")
    ax.bar(x - 0.5 * w, df_rescue["CNN İyileştirilmiş (%)"], width=w, label="CNN (İyileştirilmiş)", color="#3b82f6")
    ax.bar(x + 0.5 * w, df_rescue["YOLO Ham (%)"], width=w, label="YOLO (Ham)", color="#475569")
    ax.bar(x + 1.5 * w, df_rescue["YOLO İyileştirilmiş (%)"], width=w, label="YOLO (İyileştirilmiş)", color="#10b981")

    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(df_rescue["Senaryo"], color="#ffffff", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Doğru Sınıf Güveni (%)", color="#f1f5f9", fontsize=9)
    ax.set_title("Canlı Görüntü İşleme Kurtarma Etkisi (Ham vs. İyileştirilmiş Güven Skoru)", color="#ffffff", fontsize=11, fontweight="bold")
    ax.tick_params(axis="y", colors="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.grid(axis="y", alpha=0.18, color="#94a3b8", linestyle="--")
    ax.legend(facecolor="#0b1120", edgecolor="#475569", labelcolor="#ffffff", fontsize=8.5, ncol=4, loc="upper center")

    plt.tight_layout()
    return fig

# ==============================================================================
# 6. YENİDEN KULLANILABİLİR MOBİL UYGULAMA UI BİLEŞENLERİ
# ==============================================================================
def render_hero(badge_text, title, desc, cnn_ok, yolo_ok, active_sign_name):
    cnn_chip = '<span class="status-chip chip-ok">● Özel CNN (%98.39)</span>' if cnn_ok else '<span class="status-chip chip-warn">● CNN Eksik</span>'
    yolo_chip = '<span class="status-chip chip-ok">● YOLO11n-cls (%95.46)</span>' if yolo_ok else '<span class="status-chip chip-warn">● YOLO Eksik</span>'
    img_chip = f'<span class="status-chip chip-info">🖼️ {active_sign_name}</span>'

    st.markdown(f"""
    <div class="hero-card">
        <div>
            <div class="hero-badge">{badge_text}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-desc">{desc}</div>
        </div>
        <div class="status-chip-group">
            {cnn_chip}
            {yolo_chip}
            {img_chip}
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_section_header(title, subtitle=""):
    sub_html = f'<div class="section-subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown(f"""
    <div class="section-header">
        <div>
            <div class="section-title">{title}</div>
            {sub_html}
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_theory_card(title, body, formula=""):
    formula_html = f'<div class="formula-pill">{formula}</div>' if formula else ""
    st.markdown(f"""
    <div class="theory-card">
        <div style="font-weight:800; color:#c7d2fe; margin-bottom:4px;">📘 {title}</div>
        <div>{body}</div>
        {formula_html}
    </div>
    """, unsafe_allow_html=True)


def render_pred_card(title, preds, elapsed_ms, true_cid=None):
    if not preds:
        st.warning(f"{title}: Model yüklü değil.")
        return

    top = preds[0]
    if true_cid is None:
        card_cls = "pred-card-neutral"
        bar_cls = "conf-bar-fill"
        icon = "🎯"
        status_text = "Tahmin"
    elif top["class_id"] == true_cid:
        card_cls = "pred-card-ok"
        bar_cls = "conf-bar-fill-ok"
        icon = "✅"
        status_text = "Doğru Eşleşme"
    else:
        card_cls = "pred-card-err"
        bar_cls = "conf-bar-fill-err"
        icon = "❌"
        status_text = "Hatalı Tahmin"

    conf = min(max(top["confidence"], 0.0), 100.0)
    st.markdown(f"""
    <div class="pred-card {card_cls}">
        <div class="pred-header">
            <span class="pred-model-tag">{title}</span>
            <span class="pred-latency">⏱️ {elapsed_ms:.1f} ms</span>
        </div>
        <div class="pred-label">{icon} {top['label']}</div>
        <div class="pred-meta">
            <span>{top['category']} &nbsp;•&nbsp; {status_text}</span>
            <span style="color:#38bdf8; font-weight:800; font-family:'JetBrains Mono',monospace;">%{conf:.2f}</span>
        </div>
        <div class="conf-bar-bg">
            <div class="conf-bar-fill {bar_cls}" style="width:{conf:.1f}%;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("İlk 5 Sınıf Olasılık Dağılımı"):
        for p in preds:
            st.progress(min(int(p["confidence"]), 100), text=f"{p['label']} (ID: {p['class_id']}) — %{p['confidence']:.2f}")


def render_adas_hud(img_bgr, cnn_preds, cnn_ms, yolo_preds, yolo_ms, true_cid=None):
    """Araç içi ADAS (Gelişmiş Sürücü Destek Sistemi) Kokpit Kartı."""
    primary = cnn_preds[0] if cnn_preds else (yolo_preds[0] if yolo_preds else None)
    if primary is None:
        st.info("ADAS kokpiti için en az bir yapay zeka modeli yüklü olmalıdır.")
        return

    cid = primary["class_id"]
    info = SIGN_ENCYCLOPEDIA.get(cid, {})
    priority = info.get("priority", "Orta")
    prio_cls = "adas-priority-high" if priority in ("Kritik", "Yüksek") else ("adas-priority-med" if priority == "Orta" else "adas-priority-low")
    speed_txt = f"{info['speed_limit']} km/s" if info.get("speed_limit") is not None else "Sınır Yok / Kural"

    consensus = "Model Mutabakatı: ✅ İki Model Hemfikir"
    if cnn_preds and yolo_preds and cnn_preds[0]["class_id"] != yolo_preds[0]["class_id"]:
        consensus = f"Model Mutabakatı: ⚠️ Farklı Tahmin (YOLO: {yolo_preds[0]['label']})"

    st.markdown(f"""
    <div class="adas-hud">
        <div class="adas-hud-top">
            <span>🤖 MODEL TAHMİN PANELİ • CANLI LEVHA ALGILAMA</span>
            <span>ÖNCELİK: {priority.upper()} &nbsp;|&nbsp; HIZ: {speed_txt}</span>
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
            <div>
                <div style="font-size:12px; color:#93c5fd; font-weight:700;">AKTİF TESPİT EDİLEN LEVHA</div>
                <div style="font-size:26px; font-weight:800; color:#ffffff; letter-spacing:-0.4px; margin-top:2px;">
                    {CLASS_NAMES.get(cid, primary['label'])}
                </div>
                <div style="font-size:13px; color:#67e8f9; margin-top:4px; font-weight:600;">
                    {info.get('shape', '-')} &nbsp;•&nbsp; {info.get('color', '-')} &nbsp;•&nbsp; {consensus}
                </div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:11px; color:#93c5fd; font-weight:700;">GÜVEN SKORU</div>
                <div style="font-size:32px; font-weight:800; color:#34d399; font-family:'JetBrains Mono',monospace;">
                    %{primary['confidence']:.1f}
                </div>
            </div>
        </div>
        <div class="adas-action-box {prio_cls}">
            <div style="font-size:12px; color:#93c5fd; font-weight:700; text-transform:uppercase;">⚡ Sürücü / Otonom Araç Aksiyonu</div>
            <div style="font-size:14.5px; color:#ffffff; font-weight:700; margin-top:4px;">{info.get('adas_action', 'Trafik kurallarına uyun.')}</div>
            <div style="font-size:12.5px; color:#cbd5e1; margin-top:6px;"><b>Kural:</b> {info.get('rule', '-')}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 7. SOL MENÜ (UYGULAMA NAVİGASYONU & GÖRÜNTÜ KAYNAĞI YÖNETİCİSİ)
# ==============================================================================
cnn_model, yolo_model = get_models()
gallery = get_gallery()

NAV_ITEMS = [
    "🏠 Model & Özet",
    "🔬 Görüntü İşleme Lab",
    "⚖️ Yöntem Karşılaştırma Arenası",
    "🛠️ Özel Boru Hattı Stüdyosu",
    "🧩 Segmentasyon & 6'lı Hat",
    "🌉 YZ Kurtarma Köprüsü",
    "🎯 SIFT & Klasik Tespit",
    "📚 Levha Ansiklopedisi & Sanat",
    "📊 Akademik Rapor & Arena",
]

with st.sidebar:
    st.markdown("""
    <div class="app-brand">
        <div class="app-brand-icon">🚦</div>
        <div>
            <div class="app-brand-title">Levha Tanıma Sistemi</div>
            <div class="app-brand-sub">Görüntü İşleme & YZ Platformu</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption("UYGULAMA MODÜLLERİ")
    active_page = st.radio(
        "Modül Seçimi",
        NAV_ITEMS,
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("AKTİF GÖRÜNTÜ KAYNAĞI")
    source_mode = st.selectbox(
        "Kaynak",
        ["Hazır GTSRB Galerisi (16 Sınıf)", "Rastgele Test Görseli", "Kendi Görselini Yükle"],
        label_visibility="collapsed",
    )

    selected_bgr = None
    true_class_id = None
    selected_name = "Görsel Seçilmedi"

    if source_mode == "Hazır GTSRB Galerisi (16 Sınıf)":
        if gallery:
            choice = st.selectbox("Örnek Levha Seçin", list(gallery.keys()))
            img_path, true_class_id = gallery[choice]
            selected_bgr = cv2.imread(img_path)
            selected_name = choice
        else:
            st.error("goruntuislemedataset/Test.csv bulunamadı.")

    elif source_mode == "Rastgele Test Görseli":
        if "rnd_img" not in st.session_state:
            st.session_state.rnd_img, st.session_state.rnd_cid, st.session_state.rnd_name = get_random_test_sample()
        if st.button("🎲 Yeni Rastgele Levha", use_container_width=True):
            st.session_state.rnd_img, st.session_state.rnd_cid, st.session_state.rnd_name = get_random_test_sample()
        selected_bgr = st.session_state.rnd_img
        true_class_id = st.session_state.rnd_cid
        selected_name = st.session_state.rnd_name or "Rastgele Levha"

    else:
        up_file = st.file_uploader("Trafik levhası yükleyin", type=["png", "jpg", "jpeg"])
        if up_file is not None:
            selected_bgr = load_uploaded_image(up_file)
            selected_name = up_file.name

    if selected_bgr is not None:
        st.image(bgr_to_rgb(selected_bgr), caption=selected_name, use_container_width=True)
        m = compute_image_metrics(selected_bgr)
        h_px, w_px = selected_bgr.shape[:2]
        st.markdown(f"""
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:6px; margin-top:6px;">
            <div style="background:rgba(22,34,61,0.9); border:1px solid rgba(96,165,250,0.28); border-radius:10px; padding:8px 10px;">
                <div style="font-size:10.5px; color:#93c5fd;">ÇÖZÜNÜRLÜK</div>
                <div style="font-size:13px; font-weight:800; color:#ffffff;">{w_px}×{h_px} px</div>
            </div>
            <div style="background:rgba(22,34,61,0.9); border:1px solid rgba(96,165,250,0.28); border-radius:10px; padding:8px 10px;">
                <div style="font-size:10.5px; color:#93c5fd;">PARLAKLIK</div>
                <div style="font-size:13px; font-weight:800; color:#ffffff;">{m['brightness']:.1f} / 255</div>
            </div>
            <div style="background:rgba(22,34,61,0.9); border:1px solid rgba(96,165,250,0.28); border-radius:10px; padding:8px 10px;">
                <div style="font-size:10.5px; color:#93c5fd;">KONTRAST</div>
                <div style="font-size:13px; font-weight:800; color:#ffffff;">{m['contrast']:.1f}</div>
            </div>
            <div style="background:rgba(22,34,61,0.9); border:1px solid rgba(96,165,250,0.28); border-radius:10px; padding:8px 10px;">
                <div style="font-size:10.5px; color:#93c5fd;">KESKİNLİK</div>
                <div style="font-size:13px; font-weight:800; color:#ffffff;">{m['sharpness']:.0f}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ==============================================================================
# 8. MODÜL 1: ADAS KOKPİT & CANLI GENEL ÖZET
# ==============================================================================
if active_page == "🏠 Model & Özet":
    render_hero(
        "LEVHA TANIMA SİSTEMİ • MODEL PANELİ",
        "Levha Tanıma Sistemi — Model Tahmin & Özet",
        "Klasik OpenCV görüntü işleme algoritmaları ile GTSRB üzerinde eğitilmiş Özel CNN (%98.39) ve YOLO11n-cls (%95.46) derin öğrenme modellerini tek çatı altında birleştiren interaktif analiz platformu.",
        cnn_model is not None,
        yolo_model is not None,
        selected_name,
    )

    st.markdown("""
    <div class="kpi-grid">
        <div class="kpi-tile">
            <div class="kpi-label">🧠 ÖZEL CNN TEST BAŞARISI</div>
            <div class="kpi-value">%98.39</div>
            <span class="kpi-delta delta-pos">+2.93% vs YOLO11n-cls</span>
        </div>
        <div class="kpi-tile">
            <div class="kpi-label">⚡ YOLO11n-cls TEST BAŞARISI</div>
            <div class="kpi-value">%95.46</div>
            <span class="kpi-delta delta-neu">12.630 Test Görseli</span>
        </div>
        <div class="kpi-tile">
            <div class="kpi-label">🗂️ GTSRB VERİ SETİ</div>
            <div class="kpi-value">51.839</div>
            <span class="kpi-delta delta-neu">43 Trafik Levhası Sınıfı</span>
        </div>
        <div class="kpi-tile">
            <div class="kpi-label">🔬 GÖRÜNTÜ İŞLEME ARACI</div>
            <div class="kpi-value">25+ Yöntem</div>
            <span class="kpi-delta delta-pos">Canlı YZ Entegrasyonlu</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if selected_bgr is None:
        st.info("Sol menüden bir trafik levhası seçerek veya kendi görselinizi yükleyerek ADAS kokpitini başlatın.")
    else:
        col_hud, col_preview = st.columns([1.65, 1.0])

        cnn_preds, cnn_ms = predict_cnn(cnn_model, selected_bgr, use_internal_clahe=True)
        yolo_preds, yolo_ms = predict_yolo(yolo_model, selected_bgr)

        with col_hud:
            render_adas_hud(selected_bgr, cnn_preds, cnn_ms, yolo_preds, yolo_ms, true_class_id)
            st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
            c_m1, c_m2 = st.columns(2)
            with c_m1:
                render_pred_card("🧠 Özel CNN (LAB + CLAHE)", cnn_preds, cnn_ms, true_class_id)
            with c_m2:
                render_pred_card("⚡ YOLO11n-cls (64×64)", yolo_preds, yolo_ms, true_class_id)

        with col_preview:
            st.markdown('<div class="app-card">', unsafe_allow_html=True)
            st.markdown("**🔍 Aktif Levha & Hızlı Ön İnceleme**")
            p_tab1, p_tab2, p_tab3 = st.tabs(["Orijinal", "LAB CLAHE", "Geometri"])
            with p_tab1:
                st.image(bgr_to_rgb(selected_bgr), use_container_width=True)
            with p_tab2:
                st.image(bgr_to_rgb(apply_clahe_lab(selected_bgr, 2.5, 8)), use_container_width=True)
            with p_tab3:
                geo = analyze_sign_geometry_and_colors(selected_bgr)
                st.image(bgr_to_rgb(geo["annotated_bgr"]), caption=geo["shape_guess"], use_container_width=True)
                st.caption(f"Baskın Renk: {geo['dominant_color']} (K: %{geo['red_pct']:.1f} | M: %{geo['blue_pct']:.1f} | S: %{geo['yellow_pct']:.1f})")
            st.markdown("</div>", unsafe_allow_html=True)

        render_section_header(
            "🧭 Platform Modül Rehberi",
            "Sol menüdeki modüller arasında geçiş yaparak görüntü işlemenin tüm aşamalarını deneyimleyebilirsiniz.",
        )
        g1, g2, g3, g4 = st.columns(4)
        with g1:
            st.markdown("""
            <div class="app-card">
                <div style="font-size:20px;">🔬</div>
                <div style="font-weight:800; margin-top:6px;">Görüntü İşleme Lab</div>
                <div style="font-size:12.5px; color:#cbd5e1; margin-top:4px;">Bulanıklaştırma, CLAHE, 7 Eşikleme, Morfoloji, Kenar/Gradyan ve Renk Uzayları yan yana kıyaslama.</div>
            </div>
            """, unsafe_allow_html=True)
        with g2:
            st.markdown("""
            <div class="app-card">
                <div style="font-size:20px;">🛠️</div>
                <div style="font-weight:800; margin-top:6px;">Özel Boru Hattı</div>
                <div style="font-size:12.5px; color:#cbd5e1; margin-top:4px;">Kendi 4 adımlı OpenCV hattınızı kurun, ara çıktıları inceleyin ve anında CNN + YOLO'ya test ettirin.</div>
            </div>
            """, unsafe_allow_html=True)
        with g3:
            st.markdown("""
            <div class="app-card">
                <div style="font-size:20px;">🌉</div>
                <div style="font-weight:800; margin-top:6px;">YZ Kurtarma Köprüsü</div>
                <div style="font-size:12.5px; color:#cbd5e1; margin-top:4px;">Levhayı karanlık, sis veya gürültüyle bozun; OpenCV ön işlemesinin yapay zekayı nasıl kurtardığını görün.</div>
            </div>
            """, unsafe_allow_html=True)
        with g4:
            st.markdown("""
            <div class="app-card">
                <div style="font-size:20px;">📊</div>
                <div style="font-weight:800; margin-top:6px;">Akademik Rapor</div>
                <div style="font-size:12.5px; color:#cbd5e1; margin-top:4px;">12.630 test görseli, 8'li stres testi, radar profili, YOLO kabus testi ve tüm rapor grafikleri.</div>
            </div>
            """, unsafe_allow_html=True)

# ==============================================================================
# 9. MODÜL 2: GÖRÜNTÜ İŞLEME LABORATUVARI (TÜM KLASİK YÖNTEMLER)
# ==============================================================================
elif active_page == "🔬 Görüntü İşleme Lab":
    render_hero(
        "LEVHA TANIMA SİSTEMİ • OPENCV LAB",
        "Klasik Görüntü İşleme Laboratuvarı",
        "Bulanıklaştırma, Histogram/CLAHE, 7 farklı Eşikleme, Morfolojik Operatörler, Sobel/Scharr/Laplacian/Canny Kenar Algılama ve Renk Uzayı Ayrıştırma işlemlerini canlı parametrelerle kıyaslayın.",
        cnn_model is not None,
        yolo_model is not None,
        selected_name,
    )

    if selected_bgr is None:
        st.info("Sol menüden bir görsel seçin veya yükleyin.")
    else:
        lab_section = st.radio(
            "Laboratuvar Kategorisi",
            [
                "🫧 Bulanıklaştırma",
                "✨ Histogram & CLAHE",
                "⬛ Eşikleme (7 Yöntem)",
                "🧱 Morfoloji",
                "📐 Kenar & Gradyan",
                "🎨 Renk Uzayları",
            ],
            horizontal=True,
            label_visibility="collapsed",
        )

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        # --- 1. BULANIKLAŞTIRMA ---
        if lab_section == "🫧 Bulanıklaştırma":
            render_section_header(
                "Bulanıklaştırma ve Gürültü Giderme (Blurring & Denoising)",
                "Gaussian, Median ve Bilateral filtrelerinin kenar koruma ve gürültü temizleme performansını karşılaştırın.",
            )
            c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
            k_blur = c1.slider("Çekirdek Boyutu (Kernel)", 3, 15, 5, step=2)
            add_test_noise = c2.toggle("Önce Tuz-Biber Gürültüsü Ekle (%12)", value=False)
            add_gauss_noise = c3.toggle("Önce Gaussian Gürültü Ekle", value=False)

            base_img = selected_bgr.copy()
            np.random.seed(42)
            if add_test_noise:
                base_img = simulate_degradation(base_img, "Tuz & Biber Gürültüsü (%15)")
            if add_gauss_noise:
                base_img = simulate_degradation(base_img, "Ağır Gaussian Gürültü")

            grid = compare_all_blurs(base_img, ksize=k_blur)
            render_image_grid(grid, cols_per_row=4)

            render_theory_card(
                "Algoritma Karşılaştırması & Kullanım Rehberi",
                "<b>Gaussian Blur:</b> Çan eğrisi ağırlıklarıyla genel yumuşatma sağlar ancak kenarları bulanıklaştırır.<br>"
                "<b>Median Blur:</b> Penceredeki piksellerin medyanını alır; sensör kaynaklı <i>Tuz-Biber (Salt & Pepper)</i> gürültüsünde rakipsizdir.<br>"
                "<b>Bilateral Filter:</b> Hem uzamsal uzaklığı hem piksel renk farkını dikkate alarak levha kenarlarını bozmadan doku gürültüsünü temizler.",
                "Bilateral: W(i,j) = exp(-||x-y||² / 2σ_s²) · exp(-|I(x)-I(y)|² / 2σ_r²)",
            )

        # --- 2. HİSTOGRAM & İYİLEŞTİRME ---
        elif lab_section == "✨ Histogram & CLAHE":
            render_section_header(
                "Histogram Analizi, CLAHE, Gamma ve Unsharp Masking",
                "Düşük ışıklı veya gölgeli trafik levhalarında yerel kontrast ve keskinlik artışını canlı gözlemleyin.",
            )
            c1, c2, c3 = st.columns(3)
            clip = c1.slider("CLAHE Clip Limit", 1.0, 6.0, 2.5, step=0.5)
            unsharp = c2.slider("Unsharp Masking Gücü", 0.5, 3.0, 1.5, step=0.25)
            gamma_val = c3.slider("Gamma Düzeltme (γ)", 0.3, 2.5, 0.75, step=0.05)

            grid = compare_enhancements(selected_bgr, clip_limit=clip, unsharp_strength=unsharp)
            grid[f"Gamma Düzeltme (γ={gamma_val})"] = apply_gamma_correction(selected_bgr, gamma_val)
            grid["Otomatik Beyaz Dengesi"] = apply_gray_world_wb(selected_bgr)
            render_image_grid(grid, cols_per_row=4)

            render_section_header("📈 Orijinal vs. LAB CLAHE Histogram Değişimi", "LAB renk uzayında yalnızca L (parlaklık) kanalı eşitlendiği için kırmızı/mavi levha renkleri bozulmaz.")
            h1, h2 = st.columns(2)
            with h1:
                st.caption("Orijinal Görüntü Histogramı")
                st.pyplot(plot_rgb_gray_histogram(selected_bgr))
            with h2:
                clahe_out = apply_clahe_lab(selected_bgr, clip_limit=clip)
                st.caption(f"LAB CLAHE Sonrası (Clip={clip})")
                st.pyplot(plot_rgb_gray_histogram(clahe_out))

            render_theory_card(
                "Neden Klasik Histogram Eşitleme Yerine LAB CLAHE?",
                "Klasik histogram eşitleme tüm görüntüye tek bir dönüşüm uygular ve parlak bölgelerde aşırı patlamaya yol açar. "
                "<b>CLAHE</b> görüntüyü 8×8 karolara bölerek yerel kontrastı dengeler ve <code>clipLimit</code> ile gürültü patlamasını sınırlar. "
                "Özel CNN modelimizin zifiri karanlıkta <b>%95.9</b> doğruluk elde etmesinin temel sebebi budur.",
                "Unsharp: I_sharp = (1 + α)·I_orig - α·GaussianBlur(I_orig)",
            )

        # --- 3. EŞİKLEME ---
        elif lab_section == "⬛ Eşikleme (7 Yöntem)":
            render_section_header(
                "Görüntü Eşikleme (Thresholding — 7 Varyasyon)",
                "Global (Binary, Binary INV, Trunc, ToZero, Otsu) ve Adaptif (Mean, Gaussian) yöntemlerinin gölge ve ışık değişimlerine tepkisini kıyaslayın.",
            )
            c1, c2 = st.columns(2)
            t_val = c1.slider("Global Eşik Değeri (T)", 0, 255, 127)
            b_size = c2.slider("Adaptif Blok Boyutu", 3, 31, 11, step=2)

            grid = compare_all_thresholds(selected_bgr, thresh_val=t_val, block_size=b_size)
            render_image_grid(grid, cols_per_row=4)

            render_theory_card(
                "Global vs. Otsu vs. Adaptif Eşikleme",
                "<b>Otsu Yöntemi:</b> Histogramdaki iki sınıf arasındaki varyansı maksimize eden en iyi eşik değerini otomatik hesaplar.<br>"
                "<b>Adaptive Mean / Gaussian:</b> Görüntünün yarısı gölgede yarısı güneşteyse her pikselin komşuluğu için ayrı dinamik eşik belirler.",
                "Binary: dst(x,y) = 255 if src(x,y) > T else 0",
            )

        # --- 4. MORFOLOJİ ---
        elif lab_section == "🧱 Morfoloji":
            render_section_header(
                "Morfolojik Operatörler (Yapısal Analiz & Gürültü Temizliği)",
                "Aşındırma (Erosion), Yayma (Dilation), Açma (Opening), Kapama (Closing), Opening+Closing ve Morfolojik Gradyan.",
            )
            c1, c2, c3 = st.columns(3)
            k_m = c1.slider("Yapısal Eleman Boyutu (Kernel)", 3, 11, 3, step=2)
            it_m = c2.slider("İterasyon Sayısı", 1, 5, 1)
            bin_first = c3.toggle("İkili (Otsu) Görüntü Üzerinde Uygula", value=False)

            m_input = apply_threshold(selected_bgr, "Otsu") if bin_first else selected_bgr
            grid = compare_all_morphology(m_input, ksize=k_m, iterations=it_m)
            render_image_grid(grid, cols_per_row=4)

            render_theory_card(
                "Morfolojik İşlemlerin Rolü",
                "<b>Opening (Açma = Erosion → Dilation):</b> Arka plandaki küçük beyaz gürültü noktalarını yok eder.<br>"
                "<b>Closing (Kapama = Dilation → Erosion):</b> Rakam ve sembollerin içindeki siyah delikleri kapatarak karakter bütünlüğünü sağlar.<br>"
                "<b>Morphological Gradient (Dilation − Erosion):</b> Nesnenin dış hatlarını (sınırlarını) doğrudan ortaya çıkarır.",
                "Gradient(I) = (I ⊕ B) − (I ⊖ B)",
            )

        # --- 5. KENAR & GRADYAN ---
        elif lab_section == "📐 Kenar & Gradyan":
            render_section_header(
                "Kenar Algılama ve Gradyan Operatörleri",
                "Birinci türev (Sobel X/Y, Scharr X/Y), ikinci türev (Laplacian) ve çok aşamalı Canny algoritmasını kıyaslayın.",
            )
            c1, c2 = st.columns(2)
            low_t = c1.slider("Canny Alt Eşik (Low)", 10, 200, 50)
            high_t = c2.slider("Canny Üst Eşik (High)", 50, 300, 150)

            grid = compare_all_edges(selected_bgr, low_t=low_t, high_t=high_t)
            render_image_grid(grid, cols_per_row=3)

            render_theory_card(
                "Kenar Algılama Performans Özeti",
                "<b>Sobel / Scharr:</b> Yatay (X) ve dikey (Y) eksenlerde yoğunluk türevi hesaplar; Scharr 3×3 çekirdekte daha yüksek açısal hassasiyet sunar.<br>"
                "<b>Laplacian:</b> İkinci dereceden türev kullanır, ince kenarları yakalar ancak gürültüye duyarlıdır.<br>"
                "<b>Canny:</b> Gaussian yumuşatma + Gradyan + Non-Maximum Suppression + Çift Eşikleme (Hysteresis) sayesinde en temiz kenarları üretir.",
                "G = √(Gx² + Gy²),  θ = arctan(Gy / Gx)",
            )

        # --- 6. RENK UZAYLARI ---
        elif lab_section == "🎨 Renk Uzayları":
            render_section_header(
                "Renk Uzayı Ayrıştırma (RGB / HSV / LAB / YCrCb)",
                "Trafik levhası tespitinde ve CLAHE iyileştirmesinde hangi renk kanalının ne bilgi taşıdığını inceleyin.",
            )
            space = st.radio("Renk Uzayı Seçin:", ["HSV", "LAB", "RGB", "YCrCb"], horizontal=True)
            grid = extract_color_space_channels(selected_bgr, space=space)
            render_image_grid(grid, cols_per_row=4)

            render_theory_card(
                f"{space} Renk Uzayı Neden Önemli?",
                "<b>HSV:</b> Renk tonunu (H) ışıktan (V) ayırdığı için kırmızı/mavi trafik levhası maskelemesinde kullanılır.<br>"
                "<b>LAB:</b> İnsan gözüne en yakın algısal uzaydır; yalnızca L kanalına CLAHE uygulayarak renk sapmasını önleriz.<br>"
                "<b>YCrCb:</b> Parlaklık (Y) ve renk farklarını ayırarak sıkıştırma ve cilt/nesne analizinde tercih edilir.",
            )

# ==============================================================================
# 10. MODÜL 3: ÖZEL GÖRÜNTÜ İŞLEME BORU HATTI (PIPELINE STUDIO)
# ==============================================================================
elif active_page == "🛠️ Özel Boru Hattı Stüdyosu":
    render_hero(
        "LEVHA TANIMA SİSTEMİ • PIPELINE STUDIO",
        "Özel Görüntü İşleme Boru Hattı Stüdyosu",
        "Kendi 4 adımlı OpenCV işlem zincirinizi sırasıyla tasarlayın, her adımın ara çıktısını ve kalite metriklerini görün, son çıktıyı doğrudan Özel CNN ve YOLO11n-cls modellerinde test edin.",
        cnn_model is not None,
        yolo_model is not None,
        selected_name,
    )

    if selected_bgr is None:
        st.info("Sol menüden bir görsel seçin.")
    else:
        STEP_OPTIONS = [
            "Yok (Atla)",
            "Median Blur (Tuz-Biber Temizle)",
            "Gaussian Blur (Yumuşat)",
            "Bilateral Filter (Kenar Koru)",
            "LAB CLAHE (Yerel Kontrast)",
            "Global Histogram Eşitleme",
            "Gamma Düzeltme (Aydınlat)",
            "Otomatik Beyaz Dengesi (Gray-World)",
            "Unsharp Masking (Keskinleştir)",
            "Opening + Closing (Morfoloji)",
            "Otsu Eşikleme (Binary)",
            "Canny Kenar Haritası",
        ]

        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        st.markdown("**🎛️ Hazır Reçete Seçin veya Adımları Manuel Özelleştirin**")
        preset = st.radio(
            "Hazır Reçete",
            ["🌙 Gece Kurtarma", "🧂 Tuz-Biber Temizleme", "🌫️ Sis & Kontrast Açma", "📐 Klasik Kenar Çıkarma"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if preset == "🌙 Gece Kurtarma":
            d_steps = ["Gamma Düzeltme (Aydınlat)", "LAB CLAHE (Yerel Kontrast)", "Bilateral Filter (Kenar Koru)", "Unsharp Masking (Keskinleştir)"]
        elif preset == "🧂 Tuz-Biber Temizleme":
            d_steps = ["Median Blur (Tuz-Biber Temizle)", "LAB CLAHE (Yerel Kontrast)", "Unsharp Masking (Keskinleştir)", "Yok (Atla)"]
        elif preset == "🌫️ Sis & Kontrast Açma":
            d_steps = ["Otomatik Beyaz Dengesi (Gray-World)", "LAB CLAHE (Yerel Kontrast)", "Unsharp Masking (Keskinleştir)", "Yok (Atla)"]
        else:
            d_steps = ["Gaussian Blur (Yumuşat)", "LAB CLAHE (Yerel Kontrast)", "Opening + Closing (Morfoloji)", "Canny Kenar Haritası"]

        sc1, sc2, sc3, sc4 = st.columns(4)
        s1 = sc1.selectbox("Adım 1", STEP_OPTIONS, index=STEP_OPTIONS.index(d_steps[0]))
        s2 = sc2.selectbox("Adım 2", STEP_OPTIONS, index=STEP_OPTIONS.index(d_steps[1]))
        s3 = sc3.selectbox("Adım 3", STEP_OPTIONS, index=STEP_OPTIONS.index(d_steps[2]))
        s4 = sc4.selectbox("Adım 4", STEP_OPTIONS, index=STEP_OPTIONS.index(d_steps[3]))

        pc1, pc2, pc3, pc4 = st.columns(4)
        p_k = pc1.slider("Blur Kernel", 3, 9, 3, step=2)
        p_clip = pc2.slider("CLAHE Clip", 1.0, 5.0, 2.5, step=0.5)
        p_gamma = pc3.slider("Gamma (γ)", 0.35, 1.8, 0.65, step=0.05)
        p_sharp = pc4.slider("Unsharp Güç", 0.5, 2.5, 1.2, step=0.1)
        st.markdown("</div>", unsafe_allow_html=True)

        params = {"k": p_k, "clip": p_clip, "gamma": p_gamma, "strength": p_sharp}

        # Boru hattını çalıştır ve her aşamayı kaydet
        stages = {"0. Girdi (Orijinal)": selected_bgr.copy()}
        current = selected_bgr.copy()
        for idx, step_name in enumerate([s1, s2, s3, s4], start=1):
            if step_name != "Yok (Atla)":
                current = run_custom_pipeline_step(current, step_name, params)
                stages[f"{idx}. {step_name.split('(')[0].strip()}"] = current.copy()

        render_section_header("🪜 Adım Adım İşlem Akışı", f"Toplam {len(stages) - 1} aktif görüntü işleme adımı sırayla uygulandı.")
        render_image_grid(stages, cols_per_row=min(5, len(stages)))

        # Metrik Karşılaştırması + İndirme + YZ Tahmini
        m_in = compute_image_metrics(selected_bgr)
        m_out = compute_image_metrics(current)

        render_section_header("📊 Kalite Değişimi & Yapay Zeka Değerlendirmesi", "Tasarladığınız boru hattının görüntü kalitesine ve model tahminlerine etkisi:")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Parlaklık", f"{m_out['brightness']:.1f}", f"{m_out['brightness'] - m_in['brightness']:+.1f}")
        k2.metric("Kontrast", f"{m_out['contrast']:.1f}", f"{m_out['contrast'] - m_in['contrast']:+.1f}")
        k3.metric("Keskinlik (Laplacian)", f"{m_out['sharpness']:.0f}", f"{m_out['sharpness'] - m_in['sharpness']:+.0f}")
        k4.metric("Bilgi Entropisi", f"{m_out['entropy']:.2f}", f"{m_out['entropy'] - m_in['entropy']:+.2f}")

        ai1, ai2 = st.columns(2)
        cnn_p, cnn_t = predict_cnn(cnn_model, current, use_internal_clahe=False)
        yolo_p, yolo_t = predict_yolo(yolo_model, current)
        with ai1:
            render_pred_card("Boru Hattı Çıktısı → Özel CNN", cnn_p, cnn_t, true_class_id)
        with ai2:
            render_pred_card("Boru Hattı Çıktısı → YOLO11n-cls", yolo_p, yolo_t, true_class_id)

        st.download_button(
            "💾 Boru Hattı Final Çıktısını İndir (PNG)",
            data=encode_png(current),
            file_name="ozel_boru_hatti_cikti.png",
            mime="image/png",
        )

# ==============================================================================
# 11. MODÜL 4: SEGMENTASYON, GEOMETRİK ŞEKİL ANALİZİ & 6 ADIMLI HAT
# ==============================================================================
elif active_page == "🧩 Segmentasyon & 6'lı Hat":
    render_hero(
        "LEVHA TANIMA SİSTEMİ • SEGMENTASYON",
        "Segmentasyon, Kontur Hiyerarşisi & 6 Adımlı Klasik Hat",
        "Akademik raporlardaki 6 aşamalı klasik iyileştirme hattı, External/Internal kontur ayrımı, K-Means + Mean-Shift + Watershed segmentasyonu ve trafik levhasına özgü geometrik şekil analizi.",
        cnn_model is not None,
        yolo_model is not None,
        selected_name,
    )

    if selected_bgr is None:
        st.info("Sol menüden bir görsel seçin.")
    else:
        seg_tab1, seg_tab2, seg_tab3, seg_tab4 = st.tabs([
            "🪜 6 Adımlı Klasik Hat",
            "〰️ Kontur Hiyerarşisi",
            "🌊 K-Means & Watershed",
            "📐 Levha Geometri & Renk İmzası",
        ])

        with seg_tab1:
            render_section_header(
                "6 Adımlı Klasik İyileştirme Hattı (Pipeline)",
                "Gri Tonlama → Unsharp Masking → CLAHE → Gaussian Blur → Otsu Binary → Opening + Closing",
            )
            pipe_grid = run_classic_pipeline(selected_bgr)
            render_image_grid(pipe_grid, cols_per_row=4)
            render_theory_card(
                "Klasik 6 Adımlı Hattın Amacı",
                "Ham görüntüyü karakter/sembol ayrıştırmaya hazır temiz ikili (binary) forma dönüştürür. "
                "Unsharp Masking kenarları güçlendirir, CLAHE gölgeli bölgeleri açar, Otsu en uygun eşiği seçer ve Opening+Closing kopuk hatları birleştirir.",
            )

        with seg_tab2:
            render_section_header(
                "Hiyerarşik Kontur Analizi (External / Internal / All Contours)",
                "OpenCV cv2.RETR_CCOMP hiyerarşisi kullanılarak dış levha çerçevesi ile iç sembol/rakam delikleri ayrıştırılır.",
            )
            cnt_grid = compare_contours(selected_bgr)
            render_image_grid(cnt_grid, cols_per_row=5)

        with seg_tab3:
            render_section_header(
                "K-Means, Mean-Shift ve Watershed Segmentasyonu",
                "Renk kümeleme, uzamsal yumuşatma, mesafe dönüşümü (Distance Transform) ve Watershed sınır çıkarımı.",
            )
            k_val = st.slider("K-Means Renk Küme Sayısı (K)", 2, 8, 4)
            ws_grid = run_watershed_pipeline(selected_bgr, k=k_val)
            render_image_grid(ws_grid, cols_per_row=3)
            render_theory_card(
                "Watershed Algoritması Nasıl Çalışır?",
                "Görüntüyü topografik bir yüzey olarak ele alır; parlak pikseller tepeleri, koyu pikseller vadileri temsil eder. "
                "Distance Transform ile kesin ön plan (marker) noktaları bulunur ve havzaların birleştiği sınırlar kırmızı hatla ayrıştırılır.",
            )

        with seg_tab4:
            render_section_header(
                "Trafik Levhası Geometrik Şekil & Renk İmzası Analizi",
                "Trafik levhalarının standart renk (Kırmızı/Mavi/Sarı) ve çokgen (Üçgen/Daire/Sekizgen) kurallarına göre klasik sınıflandırma ön analizi.",
            )
            geo = analyze_sign_geometry_and_colors(selected_bgr)
            gc1, gc2, gc3 = st.columns([1.0, 1.0, 1.3])
            gc1.image(bgr_to_rgb(geo["color_mask_bgr"]), caption="HSV Birleşik Renk Maskesi", use_container_width=True)
            gc2.image(bgr_to_rgb(geo["annotated_bgr"]), caption="Çokgen Yaklaşımı (approxPolyDP)", use_container_width=True)
            with gc3:
                st.markdown(f"""
                <div class="app-card">
                    <div style="font-size:12px; color:#93c5fd; font-weight:700;">GEOMETRİK ŞEKİL TAHMİNİ</div>
                    <div style="font-size:20px; font-weight:800; color:#ffffff; margin:4px 0 10px 0;">{geo['shape_guess']}</div>
                    <div style="font-size:12px; color:#93c5fd; font-weight:700;">BASKIN RENK AİLESİ</div>
                    <div style="font-size:16px; font-weight:700; color:#38bdf8; margin:4px 0 12px 0;">{geo['dominant_color']}</div>
                    <div style="font-size:12.5px; color:#e2e8f0; line-height:1.7;">
                        • Köşe Sayısı: <b>{geo['vertices']}</b> &nbsp;|&nbsp; Dairesellik (Circularity): <b>{geo['circularity']:.2f}</b><br>
                        • 🔴 Kırmızı Oranı: <b>%{geo['red_pct']:.1f}</b><br>
                        • 🔵 Mavi Oranı: <b>%{geo['blue_pct']:.1f}</b><br>
                        • 🟡 Sarı Oranı: <b>%{geo['yellow_pct']:.1f}</b>
                    </div>
                </div>
                """, unsafe_allow_html=True)

# ==============================================================================
# 12. MODÜL 5: GÖRÜNTÜ İŞLEME → YAPAY ZEKA KURTARMA KÖPRÜSÜ (PROJENİN YILDIZI)
# ==============================================================================
elif active_page == "🌉 YZ Kurtarma Köprüsü":
    render_hero(
        "LEVHA TANIMA SİSTEMİ • GÖRÜNTÜ İŞLEME → YZ KÖPRÜSÜ",
        "Görüntü İşleme Ön İyileştirmesi Yapay Zekayı Nasıl Kurtarır?",
        "Seçili trafik levhasını zorlu çevresel koşullarla bozun, ardından klasik OpenCV iyileştirme hattıyla onarıp Özel CNN ve YOLO11n-cls tahminlerindeki canlı dönüşümü gözlemleyin.",
        cnn_model is not None,
        yolo_model is not None,
        selected_name,
    )

    if selected_bgr is None:
        st.info("Sol menüden bir görsel seçin.")
    else:
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        c1, c2 = st.columns([1.15, 1.45])
        with c1:
            deg_mode = st.selectbox(
                "1️⃣ Çevresel Bozulma Senaryosu Seçin:",
                [
                    "Zifiri Karanlık (-%75)",
                    "Tuz & Biber Gürültüsü (%15)",
                    "Ağır Gaussian Gürültü",
                    "Yoğun Sis (%65)",
                    "Hareket Bulanıklığı",
                    "Aşırı Parlama (Far)",
                    "Gece + Yağmur + Blur (Kabus)",
                    "Uzak Mesafe (14×14 Düşük Çözünürlük)",
                    "Yok (Temiz)",
                ],
            )
        with c2:
            st.markdown("**2️⃣ Kurtarma (İyileştirme) Filtrelerini Açın / Kapatın:**")
            p1, p2, p3, p4, p5, p6 = st.columns(6)
            use_med = p1.checkbox("Median", value=(deg_mode == "Tuz & Biber Gürültüsü (%15)"))
            use_bil = p2.checkbox("Bilateral", value=(deg_mode == "Ağır Gaussian Gürültü"))
            use_gam = p3.checkbox("Gamma", value=(deg_mode in ("Zifiri Karanlık (-%75)", "Gece + Yağmur + Blur (Kabus)")))
            use_clahe = p4.checkbox("CLAHE", value=True)
            use_unsharp = p5.checkbox("Unsharp", value=True)
            use_morph = p6.checkbox("Morph", value=False)
        st.markdown("</div>", unsafe_allow_html=True)

        # Bozulma uygula
        np.random.seed(42)
        if deg_mode == "Gece + Yağmur + Blur (Kabus)":
            degraded_bgr = apply_night_rain_degradation(selected_bgr)
        elif deg_mode == "Uzak Mesafe (14×14 Düşük Çözünürlük)":
            degraded_bgr = apply_lowres_degradation(selected_bgr, size=14)
        else:
            degraded_bgr = simulate_degradation(selected_bgr, deg_mode)

        # Kurtarma hattını uygula
        restored_bgr = degraded_bgr.copy()
        if use_med:
            restored_bgr = apply_blur(restored_bgr, "Median Blur", ksize=3)
        if use_bil:
            restored_bgr = apply_blur(restored_bgr, "Bilateral Filter", ksize=5)
        if use_gam:
            restored_bgr = apply_gamma_correction(restored_bgr, gamma=0.55)
        if use_clahe:
            restored_bgr = apply_clahe_lab(restored_bgr, clip_limit=2.5, tile_size=8)
        if use_unsharp:
            restored_bgr = apply_unsharp_mask(restored_bgr, strength=1.1, ksize=3)
        if use_morph:
            restored_bgr = apply_morphology(restored_bgr, "Opening + Closing", ksize=3)

        m_bef = compute_image_metrics(degraded_bgr)
        m_aft = compute_image_metrics(restored_bgr)

        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown('<div class="app-card-elevated">', unsafe_allow_html=True)
            st.markdown("### ❌ ÖNCE — Bozulmuş Ham Görüntü")
            img_l, met_l = st.columns([1.0, 1.1])
            img_l.image(bgr_to_rgb(degraded_bgr), use_container_width=True)
            with met_l:
                st.metric("Parlaklık", f"{m_bef['brightness']:.1f}")
                st.metric("Kontrast", f"{m_bef['contrast']:.1f}")
                st.metric("Keskinlik", f"{m_bef['sharpness']:.0f}")

            cnn_b, cnn_b_ms = predict_cnn(cnn_model, degraded_bgr, use_internal_clahe=False)
            yolo_b, yolo_b_ms = predict_yolo(yolo_model, degraded_bgr)
            render_pred_card("Özel CNN (Ham Girdi)", cnn_b, cnn_b_ms, true_class_id)
            render_pred_card("YOLO11n-cls (Ham Girdi)", yolo_b, yolo_b_ms, true_class_id)
            st.markdown("</div>", unsafe_allow_html=True)

        with right_col:
            st.markdown('<div class="app-card-elevated">', unsafe_allow_html=True)
            st.markdown("### ✅ SONRA — OpenCV İle İyileştirilmiş")
            img_r, met_r = st.columns([1.0, 1.1])
            img_r.image(bgr_to_rgb(restored_bgr), use_container_width=True)
            with met_r:
                st.metric("Parlaklık", f"{m_aft['brightness']:.1f}", f"{m_aft['brightness'] - m_bef['brightness']:+.1f}")
                st.metric("Kontrast", f"{m_aft['contrast']:.1f}", f"{m_aft['contrast'] - m_bef['contrast']:+.1f}")
                st.metric("Keskinlik", f"{m_aft['sharpness']:.0f}", f"{m_aft['sharpness'] - m_bef['sharpness']:+.0f}")

            cnn_a, cnn_a_ms = predict_cnn(cnn_model, restored_bgr, use_internal_clahe=False)
            yolo_a, yolo_a_ms = predict_yolo(yolo_model, restored_bgr)
            render_pred_card("Özel CNN (İyileştirilmiş)", cnn_a, cnn_a_ms, true_class_id)
            render_pred_card("YOLO11n-cls (İyileştirilmiş)", yolo_a, yolo_a_ms, true_class_id)

            st.download_button(
                "💾 İyileştirilmiş Görseli İndir (PNG)",
                data=encode_png(restored_bgr),
                file_name="kurtarilmis_levha.png",
                mime="image/png",
                use_container_width=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # --- TEK TIKLA 6 SENARYO CANLI KURTARMA BENCHMARK ---
        st.divider()
        render_section_header(
            "🚀 Tek Tıkla 6 Senaryo Canlı Kurtarma Benchmarkı",
            "Seçili levhayı 6 farklı çevresel bozulmaya sokar; ham ve OpenCV ile iyileştirilmiş hallerini her iki modelde otomatik yarıştırır.",
        )
        if st.button("⚡ 6 Senaryolu Canlı Kurtarma Testini Başlat", use_container_width=True):
            bench_scenarios = [
                ("Karanlık (-%75)", "Zifiri Karanlık (-%75)", lambda im: apply_clahe_lab(apply_gamma_correction(im, 0.55), 2.5, 8)),
                ("Tuz & Biber", "Tuz & Biber Gürültüsü (%15)", lambda im: apply_unsharp_mask(apply_clahe_lab(apply_blur(im, "Median Blur", 3), 2.0, 8), 0.8, 3)),
                ("Gaussian Gürültü", "Ağır Gaussian Gürültü", lambda im: apply_clahe_lab(apply_blur(im, "Bilateral Filter", 5), 2.0, 8)),
                ("Yoğun Sis", "Yoğun Sis (%65)", lambda im: apply_unsharp_mask(apply_clahe_lab(im, 3.0, 8), 1.2, 3)),
                ("Hareket Blur", "Hareket Bulanıklığı", lambda im: apply_unsharp_mask(apply_clahe_lab(im, 2.0, 8), 1.6, 3)),
                ("Far Parlaması", "Aşırı Parlama (Far)", lambda im: apply_clahe_lab(apply_gamma_correction(im, 1.5), 2.0, 8)),
            ]

            rows = []
            prog = st.progress(0, text="Testler çalıştırılıyor...")
            for idx, (short_name, mode_key, rescue_fn) in enumerate(bench_scenarios):
                np.random.seed(42)
                d_im = simulate_degradation(selected_bgr, mode_key)
                r_im = rescue_fn(d_im)

                c_raw, _ = predict_cnn(cnn_model, d_im, use_internal_clahe=False, top_k=1)
                c_res, _ = predict_cnn(cnn_model, r_im, use_internal_clahe=False, top_k=1)
                y_raw, _ = predict_yolo(yolo_model, d_im, top_k=1)
                y_res, _ = predict_yolo(yolo_model, r_im, top_k=1)

                def score_for(preds):
                    if not preds:
                        return 0.0
                    if true_class_id is None or preds[0]["class_id"] == true_class_id:
                        return round(preds[0]["confidence"], 1)
                    return 0.0

                rows.append({
                    "Senaryo": short_name,
                    "CNN Ham (%)": score_for(c_raw),
                    "CNN İyileştirilmiş (%)": score_for(c_res),
                    "YOLO Ham (%)": score_for(y_raw),
                    "YOLO İyileştirilmiş (%)": score_for(y_res),
                })
                prog.progress(int((idx + 1) / len(bench_scenarios) * 100), text=f"Tamamlandı: {short_name}")

            prog.empty()
            df_res = pd.DataFrame(rows)
            st.pyplot(plot_live_rescue_chart(df_res))
            st.dataframe(df_res, use_container_width=True, hide_index=True)

# ==============================================================================
# 13. MODÜL 6: SIFT HOMOGRAFİ EŞLEŞTİRME & KLASİK HSV LEVHA TESPİTİ
# ==============================================================================
elif active_page == "🎯 SIFT & Klasik Tespit":
    render_hero(
        "LEVHA TANIMA SİSTEMİ • TESPİT & EŞLEŞTİRME",
        "SIFT + FLANN Homografi & Klasik HSV Renk/Kontur Tespiti",
        "Ölçek ve dönmeden bağımsız SIFT anahtar nokta eşleştirmesi ile homografi konum tespiti ve klasik HSV renk maskesiyle otomatik levha kırpma + yapay zeka sınıflandırma hattı.",
        cnn_model is not None,
        yolo_model is not None,
        selected_name,
    )

    if selected_bgr is None:
        st.info("Sol menüden bir görsel seçin.")
    else:
        t_sift, t_hsv = st.tabs(["🔗 SIFT + FLANN Homografi", "🎯 Klasik HSV + Kontur → YZ Sınıflandırma"])

        with t_sift:
            render_section_header(
                "SIFT + FLANN Anahtar Nokta Eşleştirme & Homografi",
                "Levhanın döndürülmüş, ölçeklenmiş veya perspektifi değişmiş sahnede SIFT tanımlayıcılarıyla bulunması.",
            )
            s1, s2, s3 = st.columns(3)
            angle = s1.slider("Sahne Dönme Açısı (°)", -45, 45, 20)
            scale = s2.slider("Sahne Ölçek Oranı", 0.55, 1.45, 0.85, step=0.05)
            ratio = s3.slider("Lowe Ratio Test Eşiği", 0.50, 0.90, 0.75, step=0.05)

            q_img = cv2.resize(selected_bgr, (220, 220), interpolation=cv2.INTER_CUBIC)
            h, w = q_img.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
            scene_img = cv2.warpAffine(q_img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

            vis_sift, good_cnt, homo_ok = apply_sift_homography(q_img, scene_img, ratio=ratio)
            m1, m2, m3 = st.columns(3)
            m1.metric("İyi Eşleşme (Good Matches)", f"{good_cnt} nokta")
            m2.metric("Homografi Kutusu (RANSAC)", "✅ Tespit Edildi" if homo_ok else "⚠️ Yetersiz Nokta")
            m3.metric("Dönüşüm Parametresi", f"{angle}° / {scale:.2f}x")

            st.image(bgr_to_rgb(vis_sift), caption="SIFT + FLANN Eşleştirme ve Sarı Homografi Çerçevesi", use_container_width=True)
            render_theory_card(
                "SIFT Neden Perspektif ve Ölçek Değişimlerine Dayanıklıdır?",
                "SIFT (Scale-Invariant Feature Transform), görüntüyü farklı bulanıklık ölçeklerinde (DoG piramidi) analiz ederek baskın köşe ve dokuları yönelim bilgisiyle vektörleştirir. "
                "FLANN eşleştiricisi ve Lowe oranı ile aykırı eşleşmeler elenir, ardından RANSAC tabanlı Homografi matrisi nesnenin sahnedeki 4 köşesini çizer.",
            )

        with t_hsv:
            render_section_header(
                "Klasik HSV Renk + Kontur Tespiti → Derin Öğrenme Sınıflandırma (Çoklu Levha)",
                "Gerçek yol fotoğraflarında kırmızı/mavi renk maskesiyle tüm levha adayları bulunur, her kutu ayrı ayrı CNN ve YOLO ile sınıflandırılır.",
            )
            det_img, mask_img, detections = detect_sign_classic_hsv_with_boxes(selected_bgr)
            d1, d2 = st.columns(2)
            d1.image(bgr_to_rgb(mask_img), caption="HSV Kırmızı + Mavi Renk Maskesi", use_container_width=True)
            d2.image(bgr_to_rgb(det_img), caption=f"Geometrik Kontur Tespiti ({len(detections)} Aday)", use_container_width=True)

            if detections:
                st.success(f"Klasik görüntü işleme ile **{len(detections)} levha adayı** tespit edildi. Tüm adaylar CNN ve YOLO11n-cls ile sınıflandırılıyor:")
                for idx, item in enumerate(detections[:6], start=1):
                    crop = item["crop"]
                    x, y, w, h = item["box"]
                    st.markdown(f"#### 🔎 Aday #{idx} (Konum: x={x}, y={y}, {w}×{h} px)")
                    c_img_col, c_ai_col = st.columns([0.55, 1.85])
                    c_img_col.image(bgr_to_rgb(crop), caption=f"Aday #{idx} ROI", use_container_width=True)
                    with c_ai_col:
                        c_p, c_ms = predict_cnn(cnn_model, crop, use_internal_clahe=True)
                        y_p, y_ms = predict_yolo(yolo_model, crop)
                        r1, r2 = st.columns(2)
                        with r1:
                            render_pred_card(f"Aday #{idx} → Özel CNN", c_p, c_ms, true_class_id if len(detections) == 1 else None)
                        with r2:
                            render_pred_card(f"Aday #{idx} → YOLO11n-cls", y_p, y_ms, true_class_id if len(detections) == 1 else None)
                    st.divider()
            else:
                st.warning("Bu görselde belirgin kırmızı/mavi dış kontur adayı bulunamadı (ör. gri kısıtlama sonu levhası veya çok karanlık görüntü).")

# ==============================================================================
# 14. MODÜL 7: 43 SINIFLIK LEVHA ANSİKLOPEDİSİ & SANATSAL DÖNÜŞÜM STÜDYOSU
# ==============================================================================
elif active_page == "📚 Levha Ansiklopedisi & Sanat":
    render_hero(
        "LEVHA TANIMA SİSTEMİ • ANSİKLOPEDİ & SANAT",
        "43 Trafik Levhası Ansiklopedisi & Sanatsal Dönüşüm",
        "GTSRB veri setindeki 43 trafik levhasının sürüş kuralları, ADAS öncelik seviyeleri ve görüntü işleme notlarını keşfedin; ayrıca Karakalem, Neon Kenar ve Çizgi Roman efektlerini uygulayın.",
        cnn_model is not None,
        yolo_model is not None,
        selected_name,
    )

    tab_wiki, tab_art = st.tabs(["📚 43 Trafik Levhası Ansiklopedisi", "🎨 Sanatsal Dönüşüm Stüdyosu"])

    with tab_wiki:
        render_section_header(
            "GTSRB 43 Sınıf Bilgi Bankası",
            "Sınıf adına, kategorisine veya öncelik seviyesine göre filtreleyin.",
        )
        f1, f2, f3 = st.columns([1.4, 1.0, 1.0])
        search_q = f1.text_input("🔍 Levha Ara (örn: Hız, Viraj, DUR, Yaya)", "")
        groups = ["Tümü"] + sorted(list({v["group"] for v in SIGN_ENCYCLOPEDIA.values()}))
        sel_group = f2.selectbox("Kategori Filtresi", groups)
        sel_prio = f3.selectbox("Öncelik Seviyesi", ["Tümü", "Kritik", "Yüksek", "Orta", "Düşük"])

        filtered = []
        for cid, data in SIGN_ENCYCLOPEDIA.items():
            if search_q.strip() and search_q.lower() not in data["name"].lower() and search_q.lower() not in data["rule"].lower():
                continue
            if sel_group != "Tümü" and data["group"] != sel_group:
                continue
            if sel_prio != "Tümü" and data["priority"] != sel_prio:
                continue
            filtered.append((cid, data))

        st.caption(f"Toplam **{len(filtered)} / 43** trafik levhası listeleniyor.")

        for i in range(0, len(filtered), 2):
            cols = st.columns(2)
            for col, (cid, data) in zip(cols, filtered[i:i + 2]):
                prio_color = "#f43f5e" if data["priority"] == "Kritik" else ("#f59e0b" if data["priority"] == "Yüksek" else ("#38bdf8" if data["priority"] == "Orta" else "#10b981"))
                with col:
                    st.markdown(f"""
                    <div class="sign-wiki-card">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:11.5px; font-weight:700; color:#93c5fd;">SINIF #{cid:02d} • {data['group'].upper()}</span>
                            <span style="font-size:11px; font-weight:800; color:{prio_color}; padding:2px 8px; border-radius:999px; background:rgba(255,255,255,0.08);">{data['priority']}</span>
                        </div>
                        <div style="font-size:16.5px; font-weight:800; color:#ffffff; margin:4px 0;">{data['name']}</div>
                        <div style="font-size:12px; color:#67e8f9; margin-bottom:6px;">📐 {data['shape']} &nbsp;|&nbsp; 🎨 {data['color']}</div>
                        <div style="font-size:12.5px; color:#e2e8f0; line-height:1.45;"><b>Kural:</b> {data['rule']}</div>
                        <div style="font-size:12px; color:#c7d2fe; margin-top:6px;"><b>🔬 CV Notu:</b> {data['cv_note']}</div>
                    </div>
                    """, unsafe_allow_html=True)

    with tab_art:
        render_section_header(
            "Özel Uygulama: Sanatsal Görüntü Dönüşümü",
            "Karakalem Çizim (Color Dodge), Neon Kenar (Cyberpunk) ve Çizgi Roman (Cartoon) efektlerini canlı önizleyin ve PNG olarak indirin.",
        )
        if selected_bgr is None:
            st.info("Sol menüden bir görsel seçin veya yükleyin.")
        else:
            k_sketch = st.slider("Karakalem Yumuşatma Çekirdeği (Kernel)", 5, 51, 21, step=2)
            sketch_bgr = apply_pencil_sketch(selected_bgr, blur_ksize=k_sketch)
            neon_bgr = apply_neon_edge_art(selected_bgr)
            cartoon_bgr = apply_cartoon_effect(selected_bgr)

            render_image_grid(
                {
                    "Orijinal Görüntü": selected_bgr,
                    "✏️ Karakalem Çizim": sketch_bgr,
                    "⚡ Neon Kenar (Cyberpunk)": neon_bgr,
                    "🖼️ Çizgi Roman (Cartoon)": cartoon_bgr,
                },
                cols_per_row=4,
            )
            dl1, dl2, dl3 = st.columns(3)
            dl1.download_button("💾 Karakalem İndir", encode_png(sketch_bgr), "karakalem.png", "image/png", use_container_width=True)
            dl2.download_button("💾 Neon Kenar İndir", encode_png(neon_bgr), "neon_kenar.png", "image/png", use_container_width=True)
            dl3.download_button("💾 Çizgi Roman İndir", encode_png(cartoon_bgr), "cartoon.png", "image/png", use_container_width=True)

# ==============================================================================
# 15. MODÜL 8: AKADEMİK KARŞILAŞTIRMA RAPORU & MODEL ARENASI
# ==============================================================================
elif active_page == "📊 Akademik Rapor & Arena":
    render_hero(
        "LEVHA TANIMA SİSTEMİ • AKADEMİK RAPOR",
        "Özel CNN vs. YOLO11n-cls — Kapsamlı Akademik Rapor",
        "12.630 test görseli, 8 senaryolu dayanıklılık (stres) testi, YOLO11n-cls ekstrem kabus testi, en sık karıştırılan sınıflar ve bilimsel bulgular.",
        cnn_model is not None,
        yolo_model is not None,
        selected_name,
    )

    st.markdown("""
    <div class="kpi-grid">
        <div class="kpi-tile">
            <div class="kpi-label">🏆 GENEL TEST KAZANANI</div>
            <div class="kpi-value">Özel CNN</div>
            <span class="kpi-delta delta-pos">%98.39 vs %95.46 (+2.93%)</span>
        </div>
        <div class="kpi-tile">
            <div class="kpi-label">⚖️ PARAMETRE VERİMLİLİĞİ</div>
            <div class="kpi-value">1.33M vs 1.58M</div>
            <span class="kpi-delta delta-pos">CNN Daha Hafif Mimari</span>
        </div>
        <div class="kpi-tile">
            <div class="kpi-label">🛡️ STRES TESTİ SKORU</div>
            <div class="kpi-value">6 / 8 CNN</div>
            <span class="kpi-delta delta-neu">2 / 8 YOLO (Dönme & Çamur)</span>
        </div>
        <div class="kpi-tile">
            <div class="kpi-label">⚡ EN HIZLI ÇIKARIM</div>
            <div class="kpi-value">~0.5 ms</div>
            <span class="kpi-delta delta-neu">YOLO11n-cls (3.30 MB)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    rep_t1, rep_t2, rep_t3, rep_t4 = st.tabs([
        "📈 İnteraktif Karşılaştırma Grafikleri",
        "📋 Detaylı Metrik & Hata Tabloları",
        "🔬 Bilimsel Bulgular & Öneriler",
        "🖼️ Kayıtlı Eğitim & Test Grafikleri",
    ])

    with rep_t1:
        st.pyplot(plot_stress_comparison_chart())
        c_rad, c_night = st.columns(2)
        with c_rad:
            st.pyplot(plot_radar_profile_chart())
        with c_night:
            st.pyplot(plot_yolo_nightmare_chart())

    with rep_t2:
        render_section_header("1️⃣ Mimari ve Genel Performans Özeti", "İki model birebir aynı 33.327 eğitim, 5.882 doğrulama ve 12.630 test bölünmesiyle değerlendirilmiştir.")
        arch_df = pd.DataFrame({
            "Özellik / Metrik": [
                "Test Doğruluğu (12.630 Görsel)",
                "Hatalı Tahmin Sayısı",
                "Doğrulama Doğruluğu (Val)",
                "Parametre Sayısı",
                "Disk Boyutu",
                "Girdi Çözünürlüğü",
                "Ön İşleme",
                "Veri Çoğaltma (Augmentation)",
            ],
            "Özel CNN (Bizim Modelimiz)": [
                "%98.39 (12.427 Doğru)",
                "203 Hata",
                "%99.88 (12. Epoch)",
                "1.332.299",
                "5.08 MB (.keras)",
                "48×48 RGB",
                "LAB + CLAHE (clip=2.0)",
                "Yatay Çevirme YOK (fliplr=0)",
            ],
            "YOLO11n-cls (Ultralytics)": [
                "%95.46 (12.056 Doğru)",
                "574 Hata",
                "%99.70 (15. Epoch)",
                "1.581.107",
                "3.30 MB (.pt)",
                "64×64 RGB",
                "Ham Görüntü (CLAHE Yok)",
                "fliplr=0.5, erasing=0.4, randaugment",
            ],
        })
        st.dataframe(arch_df, use_container_width=True, hide_index=True)

        render_section_header("2️⃣ 8 Senaryolu Dayanıklılık (Stres) Testi Tablosu", "1.000 rastgele test görseli üzerinde birebir aynı bozulma parametreleriyle ölçülmüştür.")
        stress_df = pd.DataFrame({
            "Senaryo": [
                "1. Orijinal (Temiz)", "2. Zifiri Karanlık (-%75)", "3. Aşırı Parlama (Far)",
                "4. Hareket Bulanıklığı", "5. Ağır Gürültü (Noise)", "6. Kısmi Kapanma (Çamur)",
                "7. Sert Dönme (±25°)", "8. Uzak Mesafe (14×14)"
            ],
            "Özel CNN (%)": [98.0, 95.9, 86.5, 80.9, 66.2, 58.2, 65.2, 76.3],
            "YOLO11n-cls (%)": [96.4, 89.7, 85.9, 77.5, 46.3, 69.4, 82.5, 64.4],
            "Fark (CNN - YOLO)": ["+1.6%", "+6.2%", "+0.6%", "+3.4%", "+19.9%", "-11.2%", "-17.3%", "+11.9%"],
            "Kazanan": ["🏆 Özel CNN", "🏆 Özel CNN", "🏆 Özel CNN", "🏆 Özel CNN", "🏆 Özel CNN", "⚡ YOLO11n-cls", "⚡ YOLO11n-cls", "🏆 Özel CNN"],
        })
        st.dataframe(stress_df, use_container_width=True, hide_index=True)

        render_section_header("3️⃣ En Sık Karıştırılan Sınıf Çiftleri (Hata Analizi)", "YOLO11n-cls'deki tüm ana hataların yatay ayna (fliplr) kaynaklı olduğu net biçimde görülmektedir.")
        err_c1, err_c2 = st.columns(2)
        with err_c1:
            st.markdown("**🧠 Özel CNN — En Sık Karışan 3 Çift**")
            st.dataframe(pd.DataFrame({
                "Gerçek Sınıf": ["Hız Sınırı (120)", "Kaygan Yol", "Sollama Yasağı Sonu"],
                "Tahmin": ["Hız Sınırı (80)", "Sola Tehlikeli Viraj", "Sollama Yasak"],
                "Adet": [21, 11, 10],
            }), use_container_width=True, hide_index=True)
        with err_c2:
            st.markdown("**⚡ YOLO11n-cls — En Sık Karışan 5 Çift (Tümü Ayna Hatası!)**")
            st.dataframe(pd.DataFrame({
                "Gerçek Sınıf": ["Soldan Gidiniz", "İleri ve Sağa", "Sağa Tehlikeli Viraj", "İleri veya Sola", "İleri veya Sağa"],
                "Tahmin": ["Sağdan Gidiniz", "İleri ve Sola", "Sola Tehlikeli Viraj", "İleri veya Sağa", "İleri veya Sola"],
                "Adet": [47, 42, 38, 33, 27],
            }), use_container_width=True, hide_index=True)

        render_section_header("4️⃣ Klasik Görüntü İşleme Yöntemlerinin Karşılaştırma Tabloları", "Bulanıklaştırma, Kenar Algılama, Tespit, İyileştirme ve Eşikleme algoritmalarının deneysel kıyası.")
        tc1, tc2 = st.columns(2)
        with tc1:
            st.markdown("**Bulanıklaştırma ve Gürültü Giderme (Blurring)**")
            st.dataframe(pd.DataFrame({
                "Yöntem": ["Gaussian Blur", "Median Blur", "Bilateral Filter"],
                "Kenar Koruma": ["Düşük", "Orta", "Yüksek"],
                "Gürültü Giderme": ["Yüksek", "Çok Yüksek (Tuz-Biber)", "Orta-Yüksek"],
                "Başarı Durumu": ["Yüksek (Genel)", "Yüksek", "Çok Yüksek (En İyi)"],
            }), use_container_width=True, hide_index=True)

            st.markdown("**Görüntü İyileştirme (Histogram & CLAHE)**")
            st.dataframe(pd.DataFrame({
                "Yöntem": ["Histogram Eşitleme", "LAB CLAHE"],
                "Kontrast Artışı": ["Çok Yüksek", "Dengeli (Yerel)"],
                "Görsel Doğallık": ["Düşük (Aşırı Parlama)", "Yüksek (Doğal)"],
            }), use_container_width=True, hide_index=True)

        with tc2:
            st.markdown("**Kenar Algılama (Edge Detection)**")
            st.dataframe(pd.DataFrame({
                "Yöntem": ["Sobel / Scharr", "Laplacian", "Canny Edge"],
                "Hassasiyet": ["Orta", "Orta", "Yüksek"],
                "Gürültü Dayanımı": ["Orta", "Düşük", "Yüksek"],
                "Başarı Durumu": ["Orta", "Düşük-Orta", "Çok Yüksek (En Net)"],
            }), use_container_width=True, hide_index=True)

            st.markdown("**Nesne Tespiti: Klasik vs. Derin Öğrenme**")
            st.dataframe(pd.DataFrame({
                "Yöntem": ["Klasik (HSV + Kontur / Haar)", "Derin Öğrenme (Özel CNN / YOLO11n)"],
                "Hız": ["Çok Yüksek", "Yüksek (0.5–15 ms)"],
                "Genelleme & Başarı": ["Orta (Işığa duyarlı)", "Çok Yüksek (%95.5–98.4)"],
            }), use_container_width=True, hide_index=True)

        st.markdown("**Eşikleme (Thresholding) Yöntemlerinin Karşılaştırılması**")
        st.dataframe(pd.DataFrame({
            "Yöntem": ["Binary", "Binary INV", "Trunc", "ToZero", "Otsu", "Adaptive Mean / Gaussian"],
            "Gölge Dayanımı": ["Çok Düşük", "Düşük", "Orta", "Orta", "Yüksek (Otomatik)", "Çok Yüksek (Yerel Adaptif)"],
            "Kullanım Alanı": ["Homojen ışık", "Koyu nesne / açık zemin", "Parlak alan kırpma", "Detay koruma", "Çift tepeli histogram", "Dengesiz ışık & gölgeli sahneler"],
        }), use_container_width=True, hide_index=True)

    with rep_t3:
        st.markdown("""
        <div class="app-card">
            <div style="font-size:17px; font-weight:800; color:#93c5fd; margin-bottom:8px;">1️⃣ LAB + CLAHE Ön İşlemesinin Sayısal Kanıtı</div>
            <div style="font-size:14px; color:#f1f5f9; line-height:1.65;">
                Doğrulama setinde başa baş giden iki model (%99.88 vs %99.70), zorlu ışık ve gölge koşullarının yer aldığı test setinde ayrıştı.
                <b>Zifiri Karanlık (-%75)</b> senaryosunda LAB tabanlı CLAHE kullanan Özel CNN <b>%95.9</b> ile neredeyse kayıpsız çalışırken,
                ham görüntü kullanan YOLO11n-cls <b>%89.7</b>'ye, Gece+Yağmur+Blur kabus testinde ise <b>%29.2</b>'ye geriledi.
            </div>
        </div>
        <div class="app-card">
            <div style="font-size:17px; font-weight:800; color:#fda4af; margin-bottom:8px;">2️⃣ Yatay Çevirme (fliplr=0.5) Olası Etkisi</div>
            <div style="font-size:14px; color:#f1f5f9; line-height:1.65;">
                YOLO11n-cls'nin en çok karıştırdığı 5 çiftin <b>tamamı</b> birbirinin yatay ayna görüntüsüdür
                (<i>Soldan→Sağdan Gidiniz: 47 kez, İleri ve Sağa→Sola: 42 kez, Sağa→Sola Viraj: 38 kez</i>).
                Genel nesne sınıflandırmada faydalı olan <code>fliplr</code> veri çoğaltmasının, yön bildiren trafik levhalarında
                sınıf anlamını bozduğu sağ-sol ayna hatalarının olası temel nedeni olarak değerlendirilmektedir.
            </div>
        </div>
        <div class="app-card">
            <div style="font-size:17px; font-weight:800; color:#6ee7b7; margin-bottom:8px;">3️⃣ Gelecek Çalışmalar & Hibrit Öneri</div>
            <div style="font-size:14px; color:#f1f5f9; line-height:1.65;">
                YOLO11n-cls yalnızca <b>Kısmi Kapanma (+11.2%)</b> ve <b>Sert Dönme (+17.3%)</b> testlerinde öne çıktı; bunun nedeni eğitimde
                <code>erasing=0.4</code> ve <code>randaugment</code> kullanmasıdır. Özel CNN eğitimine <b>fliplr=0</b> şartıyla rastgele döndürme (±20°)
                ve rastgele silme (Cutout / Random Erasing) eklendiğinde, iki mimarinin güçlü yanları tek modelde birleştirilebilir.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with rep_t4:
        g_sub1, g_sub2 = st.tabs(["🧠 Özel CNN Rapor Grafikleri (models/)", "⚡ YOLO11n-cls Rapor Grafikleri (models/yolo_test_sonuclari/)"])
        with g_sub1:
            cnn_imgs = [
                ("Eğitim & Doğrulama Süreci", "models/egitim_grafigi.png"),
                ("43×43 Karmaşıklık Matrisi", "models/confusion_matrix.png"),
                ("8 Senaryolu Stres Testi", "models/stres_testi_sonuclari.png"),
                ("Yüksek Güvenle Yanılınan En Zorlu 12 Hata", "models/en_zor_hatalar.png"),
                ("Rastgele Test Örnekleri", "models/test_ornekleri.png"),
            ]
            cols = st.columns(2)
            shown = 0
            for title, path in cnn_imgs:
                if os.path.exists(path):
                    cols[shown % 2].image(path, caption=title, use_container_width=True)
                    shown += 1
            if shown == 0:
                st.info("models/ klasöründe kayıtlı PNG grafik bulunamadı.")

        with g_sub2:
            yolo_imgs = [
                ("YOLO11n-cls Karmaşıklık Matrisi", "models/yolo_test_sonuclari/yolo_confusion_matrix.png"),
                ("YOLO11n-cls 8 Senaryolu Stres Testi", "models/yolo_test_sonuclari/yolo_stres_testi_sonuclari.png"),
                ("YOLO11n-cls Ekstrem (Kabus) Koşullar Testi", "models/yolo_test_sonuclari/yolo_ekstrem_stres_testi.png"),
                ("YOLO11n-cls En Zorlu 12 Hata", "models/yolo_test_sonuclari/yolo_en_zor_hatalar.png"),
                ("YOLO11n-cls Rastgele 12 Test Örneği", "models/yolo_test_sonuclari/yolo_test_ornekleri.png"),
            ]
            cols = st.columns(2)
            shown = 0
            for title, path in yolo_imgs:
                if os.path.exists(path):
                    cols[shown % 2].image(path, caption=title, use_container_width=True)
                    shown += 1
            if shown == 0:
                st.info("models/yolo_test_sonuclari/ klasöründe kayıtlı PNG grafik bulunamadı.")

                # ==============================================================================
# 16. MODÜL 9: YÖNTEM KARŞILAŞTIRMA ARENASI (HANGİ YÖNTEM DAHA İYİ?)
# ==============================================================================
elif active_page == "⚖️ Yöntem Karşılaştırma Arenası":
    render_hero(
        "LEVHA TANIMA SİSTEMİ • YÖNTEM ARENASI",
        "⚖️ Görüntü İşleme Yöntemleri Karşılaştırma Arenası",
        "Gaussian, Median, Bilateral, CLAHE, Unsharp, Eşikleme ve Morfoloji yöntemlerini seçili trafik levhası üzerinde birebir kapıştırın; hangisinin daha iyi olduğunu hem görüntü metrikleri hem de CNN + YOLO skorlarıyla görün.",
        cnn_model is not None,
        yolo_model is not None,
        selected_name,
    )

    if selected_bgr is None:
        st.info("Sol menüden bir görsel seçin veya yükleyin.")
    else:
        METHODS_MAP = {
            "Orijinal (İşlemsiz)": lambda im: im.copy(),
            "LAB CLAHE (Yerel Kontrast)": lambda im: apply_clahe_lab(im, clip_limit=2.5, tile_size=8),
            "Unsharp Masking (Keskinleştirme)": lambda im: apply_unsharp_mask(im, strength=1.4, ksize=3),
            "Gaussian Blur (5x5)": lambda im: apply_blur(im, "Gaussian Blur", ksize=5),
            "Median Blur (5x5)": lambda im: apply_blur(im, "Median Blur", ksize=5),
            "Bilateral Filter (Kenar Koruyan)": lambda im: apply_blur(im, "Bilateral Filter", ksize=5),
            "Klasik Histogram Eşitleme": lambda im: apply_hist_equalization(im),
            "Otsu Eşikleme (Binary)": lambda im: apply_threshold(im, "Otsu"),
            "Adaptive Mean Eşikleme": lambda im: apply_threshold(im, "Adaptive Mean", block_size=11),
            "Opening + Closing (Morfoloji)": lambda im: apply_morphology(im, "Opening + Closing", ksize=3),
            "Canny Kenar Algılama": lambda im: apply_edge_detection(im, "Canny", 50, 150),
        }

        arena_t1, arena_t2 = st.tabs(["🥊 Birebir Kapıştırma (Yöntem A vs. Yöntem B)", "🏆 Tüm Yöntemleri Yarıştır (Otomatik Sıralama)"])

        # --- TAB 1: BİREBİR KAPIŞTIRMA ---
        with arena_t1:
            render_section_header(
                "İki Yöntemi Yan Yana Kapıştır",
                "İsterseniz önce levhaya gürültü/karanlık ekleyip hangi yöntemin daha iyi kurtardığını test edebilirsiniz.",
            )
            ac1, ac2, ac3 = st.columns([1.2, 1.2, 1.0])
            method_names = list(METHODS_MAP.keys())
            m_a = ac1.selectbox("🔵 Yöntem A", method_names, index=1)  # LAB CLAHE
            m_b = ac2.selectbox("🟣 Yöntem B", method_names, index=3)  # Gaussian Blur
            pre_deg = ac3.selectbox(
                "Ön Bozulma (Opsiyonel)",
                ["Yok (Temiz)", "Zifiri Karanlık (-%75)", "Tuz & Biber Gürültüsü (%15)", "Ağır Gaussian Gürültü", "Yoğun Sis (%65)"],
            )

            np.random.seed(42)
            base_im = simulate_degradation(selected_bgr, pre_deg)
            img_a = METHODS_MAP[m_a](base_im)
            img_b = METHODS_MAP[m_b](base_im)

            met_a = compute_image_metrics(img_a)
            met_b = compute_image_metrics(img_b)

            cnn_a, cnn_a_ms = predict_cnn(cnn_model, img_a, use_internal_clahe=False)
            yolo_a, yolo_a_ms = predict_yolo(yolo_model, img_a)
            cnn_b, cnn_b_ms = predict_cnn(cnn_model, img_b, use_internal_clahe=False)
            yolo_b, yolo_b_ms = predict_yolo(yolo_model, img_b)

            def get_ai_score(c_preds, y_preds):
                c_s = c_preds[0]["confidence"] if (c_preds and (true_class_id is None or c_preds[0]["class_id"] == true_class_id)) else 0.0
                y_s = y_preds[0]["confidence"] if (y_preds and (true_class_id is None or y_preds[0]["class_id"] == true_class_id)) else 0.0
                return (c_s + y_s) / 2.0

            score_a = get_ai_score(cnn_a, yolo_a)
            score_b = get_ai_score(cnn_b, yolo_b)

            if score_a > score_b + 0.5:
                st.success(f"🏆 **KAZANAN: {m_a}** — Ortalama YZ Doğruluk Güveni: **%{score_a:.1f}** (vs %{score_b:.1f})")
            elif score_b > score_a + 0.5:
                st.success(f"🏆 **KAZANAN: {m_b}** — Ortalama YZ Doğruluk Güveni: **%{score_b:.1f}** (vs %{score_a:.1f})")
            else:
                st.info(f"🤝 **BERABERE!** İki yöntem de benzer YZ performansı verdi (%{score_a:.1f} vs %{score_b:.1f}). Keskinlik ve kontrast değerlerine bakarak karar verebilirsiniz.")

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f'<div class="app-card-elevated"><h3>🔵 {m_a}</h3>', unsafe_allow_html=True)
                st.image(bgr_to_rgb(img_a), width=260)
                k1, k2, k3 = st.columns(3)
                k1.metric("Kontrast", f"{met_a['contrast']:.1f}")
                k2.metric("Keskinlik", f"{met_a['sharpness']:.0f}")
                k3.metric("Entropi", f"{met_a['entropy']:.2f}")
                render_pred_card(f"Özel CNN ({m_a})", cnn_a, cnn_a_ms, true_class_id)
                render_pred_card(f"YOLO11n-cls ({m_a})", yolo_a, yolo_a_ms, true_class_id)
                st.markdown("</div>", unsafe_allow_html=True)

            with col_b:
                st.markdown(f'<div class="app-card-elevated"><h3>🟣 {m_b}</h3>', unsafe_allow_html=True)
                st.image(bgr_to_rgb(img_b), width=260)
                k1, k2, k3 = st.columns(3)
                k1.metric("Kontrast", f"{met_b['contrast']:.1f}", f"{met_b['contrast'] - met_a['contrast']:+.1f}")
                k2.metric("Keskinlik", f"{met_b['sharpness']:.0f}", f"{met_b['sharpness'] - met_a['sharpness']:+.0f}")
                k3.metric("Entropi", f"{met_b['entropy']:.2f}", f"{met_b['entropy'] - met_a['entropy']:+.2f}")
                render_pred_card(f"Özel CNN ({m_b})", cnn_b, cnn_b_ms, true_class_id)
                render_pred_card(f"YOLO11n-cls ({m_b})", yolo_b, yolo_b_ms, true_class_id)
                st.markdown("</div>", unsafe_allow_html=True)

        # --- TAB 2: TÜM YÖNTEMLERİ YARIŞTIR ---
        with arena_t2:
            render_section_header(
                "Tüm Görüntü İşleme Yöntemlerini Otomatik Yarıştır",
                "11 yöntemin tamamını seçili levhada çalıştırır; CNN + YOLO ortalama güvenine göre en iyi yöntemi sıralar.",
            )
            tour_deg = st.selectbox(
                "Turnuva Koşulu:",
                ["Yok (Temiz)", "Zifiri Karanlık (-%75)", "Tuz & Biber Gürültüsü (%15)", "Ağır Gaussian Gürültü", "Yoğun Sis (%65)"],
                key="tour_deg",
            )
            if st.button("🚀 11 Yöntemi Yarıştır ve Şampiyonu Bul", use_container_width=True):
                np.random.seed(42)
                t_base = simulate_degradation(selected_bgr, tour_deg)
                results_rows = []
                prog = st.progress(0, text="Yöntemler değerlendiriliyor...")

                for idx, (m_name, fn) in enumerate(METHODS_MAP.items()):
                    out_im = fn(t_base)
                    met = compute_image_metrics(out_im)
                    cp, _ = predict_cnn(cnn_model, out_im, use_internal_clahe=False, top_k=1)
                    yp, _ = predict_yolo(yolo_model, out_im, top_k=1)

                    c_ok = cp[0]["confidence"] if (cp and (true_class_id is None or cp[0]["class_id"] == true_class_id)) else 0.0
                    y_ok = yp[0]["confidence"] if (yp and (true_class_id is None or yp[0]["class_id"] == true_class_id)) else 0.0
                    avg_ai = (c_ok + y_ok) / 2.0

                    results_rows.append({
                        "Yöntem": m_name,
                        "CNN Doğru Güven (%)": round(c_ok, 1),
                        "YOLO Doğru Güven (%)": round(y_ok, 1),
                        "Ortalama YZ Skoru (%)": round(avg_ai, 1),
                        "Kontrast": round(met["contrast"], 1),
                        "Keskinlik": round(met["sharpness"], 0),
                    })
                    prog.progress(int((idx + 1) / len(METHODS_MAP) * 100), text=f"Test edildi: {m_name}")

                prog.empty()
                df_rank = pd.DataFrame(results_rows).sort_values(by="Ortalama YZ Skoru (%)", ascending=False).reset_index(drop=True)
                winner = df_rank.iloc[0]

                st.success(f"🏆 **TURNUVA ŞAMPİYONU ({tour_deg}): {winner['Yöntem']}** — Ortalama YZ Skoru: **%{winner['Ortalama YZ Skoru (%)']:.1f}**")
                st.dataframe(df_rank, use_container_width=True, hide_index=True)