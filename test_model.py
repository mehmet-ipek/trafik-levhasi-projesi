import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# --- AYARLAR ---
DATA_DIR = "goruntuislemedataset"
MODEL_PATH = "models/traffic_cnn.keras"
IMG_SIZE = 48

# GTSRB 43 Sınıfın Türkçe İsimleri
CLASSES = {
    0: "Hız Sınırı (20)", 1: "Hız Sınırı (30)", 2: "Hız Sınırı (50)",
    3: "Hız Sınırı (60)", 4: "Hız Sınırı (70)", 5: "Hız Sınırı (80)",
    6: "80 Hız Sınırı Sonu", 7: "Hız Sınırı (100)", 8: "Hız Sınırı (120)",
    9: "Sollama Yasak", 10: "Kamyonlar İçin Sollama Yasak", 11: "Ana Yol-Tali Yol Kavşağı",
    12: "Ana Yol", 13: "Yol Ver", 14: "DUR (STOP)", 15: "Taşıt Trafiğine Kapalı",
    16: "Kamyon Giremez", 17: "Girişi Olmayan Yol", 18: "Dikkat",
    19: "Sola Tehlikeli Viraj", 20: "Sağa Tehlikeli Viraj", 21: "Tehlikeli Virajlar",
    22: "Kasisli Yol", 23: "Kaygan Yol", 24: "Sağdan Daralan Yol",
    25: "Yol Çalışması", 26: "Işıklı İşaret Cihazı", 27: "Yaya Geçidi",
    28: "Okul Geçidi", 29: "Bisiklet Geçebilir", 30: "Gizli Buzlanma",
    31: "Vahşi Hayvan Çıkabilir", 32: "Tüm Yasakların Sonu", 33: "İleriden Sağa Mecburi",
    34: "İleriden Sola Mecburi", 35: "İleri Mecburi Yön", 36: "İleri ve Sağa Mecburi",
    37: "İleri ve Sola Mecburi", 38: "Sağdan Gidiniz", 39: "Soldan Gidiniz",
    40: "Ada Etrafında Dönünüz", 41: "Sollama Yasağı Sonu", 42: "Kamyon Sollama Yasağı Sonu"
}

def apply_clahe(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

# 1. Modeli ve Test CSV'yi Yükle
print("Model yükleniyor...")
model = load_model(MODEL_PATH)
df = pd.read_csv(os.path.join(DATA_DIR, "Test.csv"))

# 2. Rastgele 12 Test Görseli Seç
samples = df.sample(12)

plt.figure(figsize=(15, 10))
dogru_sayisi = 0

for i, (_, row) in enumerate(samples.iterrows()):
    img_path = os.path.join(DATA_DIR, row["Path"])
    img_bgr = cv2.imread(img_path)
    true_id = int(row["ClassId"])

    # Ön işleme ve Tahmin
    img_clahe = apply_clahe(img_bgr)
    img_resized = cv2.resize(img_clahe, (IMG_SIZE, IMG_SIZE))
    input_tensor = np.expand_dims(img_resized.astype(np.float32) / 255.0, axis=0)

    preds = model.predict(input_tensor, verbose=0)[0]
    pred_id = int(np.argmax(preds))
    confidence = float(preds[pred_id]) * 100

    is_correct = (pred_id == true_id)
    if is_correct:
        dogru_sayisi += 1

    # Görseli Çiz (Orijinal RGB haliyle)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    plt.subplot(3, 4, i + 1)
    plt.imshow(img_rgb)
    plt.axis("off")

    color = "green" if is_correct else "red"
    title = f"Tahmin: {CLASSES[pred_id]} (%{confidence:.1f})\nGerçek: {CLASSES[true_id]}"
    plt.title(title, color=color, fontsize=9)

plt.suptitle(f"Rastgele 12 Test Görseli — Doğru: {dogru_sayisi}/12", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("models/test_ornekleri.png", dpi=150)
print(f"\nSonuç: 12 rastgele test görselinden {dogru_sayisi} tanesi doğru bilindi!")
print("Görsel kaydedildi: models/test_ornekleri.png")
plt.show()