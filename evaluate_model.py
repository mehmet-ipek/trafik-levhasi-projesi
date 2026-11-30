import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model

DATA_DIR = "goruntuislemedataset"
MODEL_PATH = "models/traffic_cnn.keras"
IMG_SIZE = 48

CLASSES = {
    0: "Hız Sınırı (20)", 1: "Hız Sınırı (30)", 2: "Hız Sınırı (50)",
    3: "Hız Sınırı (60)", 4: "Hız Sınırı (70)", 5: "Hız Sınırı (80)",
    6: "80 Hız Sınırı Sonu", 7: "Hız Sınırı (100)", 8: "Hız Sınırı (120)",
    9: "Sollama Yasak", 10: "Kamyon Sollama Yasak", 11: "Ana Yol-Tali Yol",
    12: "Ana Yol", 13: "Yol Ver", 14: "DUR (STOP)", 15: "Taşıt Trafiğine Kapalı",
    16: "Kamyon Giremez", 17: "Girişi Olmayan Yol", 18: "Dikkat",
    19: "Sola Tehlikeli Viraj", 20: "Sağa Tehlikeli Viraj", 21: "Tehlikeli Virajlar",
    22: "Kasisli Yol", 23: "Kaygan Yol", 24: "Sağdan Daralan Yol",
    25: "Yol Çalışması", 26: "Işıklı İşaret", 27: "Yaya Geçidi",
    28: "Okul Geçidi", 29: "Bisiklet Geçebilir", 30: "Gizli Buzlanma",
    31: "Vahşi Hayvan", 32: "Tüm Yasakların Sonu", 33: "Sağa Mecburi",
    34: "Sola Mecburi", 35: "İleri Mecburi", 36: "İleri ve Sağa",
    37: "İleri ve Sola", 38: "Sağdan Gidiniz", 39: "Soldan Gidiniz",
    40: "Ada Etrafında Dön", 41: "Sollama Yasağı Sonu", 42: "Kamyon Sollama Sonu"
}

def apply_clahe(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

print("Model ve 12.630 test görseli yükleniyor...")
model = load_model(MODEL_PATH)
df = pd.read_csv(os.path.join(DATA_DIR, "Test.csv"))

X_test = []
y_true = []
paths = []

for idx, row in df.iterrows():
    img_path = os.path.join(DATA_DIR, row["Path"])
    img = cv2.imread(img_path)
    if img is None:
        continue
    img_clahe = apply_clahe(img)
    img_resized = cv2.resize(img_clahe, (IMG_SIZE, IMG_SIZE))
    X_test.append(img_resized)
    y_true.append(int(row["ClassId"]))
    paths.append(img_path)

X_test = np.array(X_test, dtype=np.float32) / 255.0
y_true = np.array(y_true)

print("Tahminler hesaplanıyor...")
probs = model.predict(X_test, batch_size=128, verbose=1)
y_pred = np.argmax(probs, axis=1)
confidences = np.max(probs, axis=1)

# 1. GENEL DOĞRULUK
acc = np.mean(y_pred == y_true) * 100
wrong_indices = np.where(y_pred != y_true)[0]
print(f"\n==========================================")
print(f"TOPLAM TEST GÖRSELİ : {len(y_true)}")
print(f"DOĞRU TAHMİN        : {len(y_true) - len(wrong_indices)}")
print(f"YANLIŞ TAHMİN       : {len(wrong_indices)}")
print(f"GENEL DOĞRULUK      : %{acc:.2f}")
print(f"==========================================\n")

# 2. SINIF BAZLI EN ZAYIF 5 SINIF
report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
class_f1 = [(int(k), v["f1-score"], int(v["support"])) for k, v in report.items() if k.isdigit()]
class_f1.sort(key=lambda x: x[1])

print("--- EN ZORLANILAN 5 SINIF (F1-Score) ---")
for cid, f1, sup in class_f1[:5]:
    print(f"  Sınıf {cid:2d} ({CLASSES[cid]:<22}): F1 = %{f1*100:.2f} (Test adedi: {sup})")

print("\n--- EN BAŞARILI 5 SINIF (F1-Score) ---")
for cid, f1, sup in class_f1[-5:][::-1]:
    print(f"  Sınıf {cid:2d} ({CLASSES[cid]:<22}): F1 = %{f1*100:.2f} (Test adedi: {sup})")

# 3. EN ÇOK KARIŞTIRILAN LEVHA ÇİFTLERİ
cm = confusion_matrix(y_true, y_pred)
cm_no_diag = cm.copy()
np.fill_diagonal(cm_no_diag, 0)

pairs = []
for i in range(43):
    for j in range(43):
        if cm_no_diag[i, j] > 0:
            pairs.append((cm_no_diag[i, j], i, j))
pairs.sort(reverse=True)

print("\n--- EN ÇOK KARIŞTIRILAN 8 LEVHA ÇİFTİ ---")
for count, t_id, p_id in pairs[:8]:
    print(f"  {count:2d} kez: Gerçek [{CLASSES[t_id]}]  -->  Tahmin [{CLASSES[p_id]}]")

# 4. CONFUSION MATRIX KAYDET
plt.figure(figsize=(14, 12))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title(f"GTSRB 43 Sınıf Karmaşıklık Matrisi (Doğruluk: %{acc:.2f})", fontsize=14)
plt.colorbar()
plt.xlabel("Tahmin Edilen Sınıf ID")
plt.ylabel("Gerçek Sınıf ID")
plt.tight_layout()
plt.savefig("models/confusion_matrix.png", dpi=150)
plt.close()

# 5. MODELİN EN EMİN OLUP YANILDIĞI 12 ZORLU HATA
wrong_sorted = wrong_indices[np.argsort(-confidences[wrong_indices])][:12]
plt.figure(figsize=(15, 10))
for i, idx in enumerate(wrong_sorted):
    img_bgr = cv2.imread(paths[idx])
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    plt.subplot(3, 4, i + 1)
    plt.imshow(img_rgb)
    plt.axis("off")
    plt.title(
        f"Tahmin: {CLASSES[y_pred[idx]]} (%{confidences[idx]*100:.1f})\nGerçek: {CLASSES[y_true[idx]]}",
        color="red", fontsize=9
    )

plt.suptitle("Modelin En Yüksek Güvenle Yanıldığı 12 Görsel", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("models/en_zor_hatalar.png", dpi=150)
print("\nKaydedildi: models/confusion_matrix.png ve models/en_zor_hatalar.png")
plt.show()