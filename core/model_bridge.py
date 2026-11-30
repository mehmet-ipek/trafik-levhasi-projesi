import os
import time
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from ultralytics import YOLO
from core.image_ops import apply_clahe_lab

# --- ÖNBELLEK ---
_TEST_DF_CACHE = None

# --- MODEL VE VERİ SETİ YOLLARI ---
CNN_MODEL_PATH = "models/traffic_cnn.keras"
YOLO_MODEL_PATH = "runs/classify/models/yolo11n_cls/weights/best.pt"
DATA_DIR = "goruntuislemedataset"

# --- 43 SINIFIN TÜRKÇE İSİMLERİ ---
CLASS_NAMES = {
    0: "Hız Sınırı (20)", 1: "Hız Sınırı (30)", 2: "Hız Sınırı (50)", 3: "Hız Sınırı (60)",
    4: "Hız Sınırı (70)", 5: "Hız Sınırı (80)", 6: "80 Hız Sınırı Sonu", 7: "Hız Sınırı (100)",
    8: "Hız Sınırı (120)", 9: "Sollama Yasak", 10: "Kamyon Sollama Yasak", 11: "Ana Yol-Tali Yol",
    12: "Ana Yol", 13: "Yol Ver", 14: "DUR (STOP)", 15: "Taşıt Trafiğine Kapalı",
    16: "Kamyon Giremez", 17: "Girişi Olmayan Yol", 18: "Dikkat", 19: "Sola Tehlikeli Viraj",
    20: "Sağa Tehlikeli Viraj", 21: "Tehlikeli Virajlar", 22: "Kasisli Yol", 23: "Kaygan Yol",
    24: "Sağdan Daralan Yol", 25: "Yol Çalışması", 26: "Trafik Işıkları", 27: "Yaya Geçidi",
    28: "Okul Geçidi", 29: "Bisiklet Geçebilir", 30: "Buzlanma Tehlikesi", 31: "Vahşi Hayvan",
    32: "Tüm Yasakların Sonu", 33: "İleri ve Sağa", 34: "İleri ve Sola", 35: "İleri Mecburi",
    36: "İleri veya Sağa", 37: "İleri veya Sola", 38: "Sağdan Gidiniz", 39: "Soldan Gidiniz",
    40: "Ada Etrafında Dönüş", 41: "Sollama Yasağı Sonu", 42: "Kamyon Sollama Sonu"
}

# --- LEVHA KATEGORİLERİ (SUNUM BİLGİ KARTI İÇİN) ---
def get_sign_category(class_id):
    if class_id in [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16, 17]:
        return "🔴 Yasaklama / Kısıtlama"
    elif class_id in [6, 32, 41, 42]:
        return "⚪ Kısıtlama Sonu"
    elif class_id in [11, 12, 13, 14]:
        return "🟡 Öncelik / Kavşak"
    elif class_id in [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]:
        return "⚠️ Tehlike Uyarı"
    elif class_id in [33, 34, 35, 36, 37, 38, 39, 40]:
        return "🔵 Mecburi Yön"
    return "🚦 Trafik Levhası"


def load_cnn_model():
    """Özel CNN (.keras) modelini yükler."""
    if not os.path.exists(CNN_MODEL_PATH):
        return None
    return tf.keras.models.load_model(CNN_MODEL_PATH)


def load_yolo_model():
    """Eğitilmiş YOLO11n-cls (.pt) modelini yükler."""
    if not os.path.exists(YOLO_MODEL_PATH):
        return None
    return YOLO(YOLO_MODEL_PATH)


def predict_cnn(model, img_bgr, use_internal_clahe=False, top_k=5):
    """Özel CNN ile hızlı çıkarım (model.predict yerine doğrudan çağrı — donmayı bitirir)."""
    if model is None:
        return [], 0.0

    t0 = time.perf_counter()
    proc = apply_clahe_lab(img_bgr) if use_internal_clahe else img_bgr.copy()
    rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (48, 48), interpolation=cv2.INTER_AREA)
    x = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)

    # Doğrudan çağrı: 10x daha hızlı, takılma yapmaz
    probs = model(x, training=False).numpy()[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    top_indices = np.argsort(probs)[::-1][:top_k]
    preds = [
        {
            "class_id": int(idx),
            "label": CLASS_NAMES.get(int(idx), f"Sınıf {idx}"),
            "category": get_sign_category(int(idx)),
            "confidence": float(probs[idx] * 100.0),
        }
        for idx in top_indices
    ]
    return preds, elapsed_ms


def predict_yolo(model, img_bgr, top_k=5):
    """YOLO11n-cls modeli ile tahmin yapar ve çıkarım süresini (ms) döndürür."""
    if model is None:
        return [], 0.0

    t0 = time.perf_counter()
    results = model.predict(img_bgr, imgsz=64, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    r = results[0]
    probs = r.probs.data.cpu().numpy()
    top_indices = np.argsort(probs)[::-1][:top_k]

    preds = []
    for idx in top_indices:
        cls_id = int(model.names[int(idx)])
        preds.append({
            "class_id": cls_id,
            "label": CLASS_NAMES.get(cls_id, f"Sınıf {cls_id}"),
            "category": get_sign_category(cls_id),
            "confidence": float(probs[idx] * 100.0),
        })
    return preds, elapsed_ms


def get_sample_gallery():
    """
    GTSRB Test.csv içinden sunumda en çok dikkat çeken 16 farklı sınıftan
    yüksek çözünürlüklü örnek levhaları otomatik olarak listeler.
    """
    csv_path = os.path.join(DATA_DIR, "Test.csv")
    if not os.path.exists(csv_path):
        return {}

    df = pd.read_csv(csv_path)
    target_classes = [14, 2, 5, 13, 17, 12, 9, 18, 19, 20, 23, 25, 27, 33, 38, 40]
    gallery = {}

    for cid in target_classes:
        subset = df[df["ClassId"] == cid]
        if len(subset) > 0:
            big = subset[subset["Width"] >= 55]
            row = big.iloc[0] if len(big) > 0 else subset.iloc[0]
            full_path = os.path.join(DATA_DIR, row["Path"])
            if os.path.exists(full_path):
                gallery[f"{CLASS_NAMES[cid]} (Sınıf {cid})"] = (full_path, cid)

    return gallery


def get_random_test_sample():
    """Test.csv'yi yalnızca 1 kez RAM'e yükler, sonraki tıklamalarda anında (<1 ms) görsel getirir."""
    global _TEST_DF_CACHE
    csv_path = os.path.join(DATA_DIR, "Test.csv")
    if not os.path.exists(csv_path):
        return None, None, None

    if _TEST_DF_CACHE is None:
        df = pd.read_csv(csv_path)
        big = df[df["Width"] >= 45]
        _TEST_DF_CACHE = big if len(big) > 0 else df

    row = _TEST_DF_CACHE.sample(n=1).iloc[0]
    full_path = os.path.join(DATA_DIR, row["Path"])
    cid = int(row["ClassId"])
    if os.path.exists(full_path):
        return cv2.imread(full_path), cid, f"{CLASS_NAMES[cid]} (Sınıf {cid})"
    return None, None, None