import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

DATA_DIR = "goruntuislemedataset"
MODEL_PATH = "models/traffic_cnn.keras"
IMG_SIZE = 48
SAMPLE_COUNT = 1000  # Hızlı ve istatistiksel olarak güçlü sonuç için 1000 görsel

def apply_clahe(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

# --- AĞIR BOZULMA (STRES) FONKSİYONLARI ---
def degrade_dark(img):
    return np.clip(img.astype(np.float32) * 0.25, 0, 255).astype(np.uint8)

def degrade_glare(img):
    return np.clip(img.astype(np.float32) * 1.8 + 65, 0, 255).astype(np.uint8)

def degrade_motion_blur(img):
    kernel = np.zeros((9, 9))
    kernel[4, :] = np.ones(9) / 9.0
    return cv2.filter2D(img, -1, kernel)

def degrade_noise(img):
    noise = np.random.normal(0, 35, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def degrade_occlusion(img):
    out = img.copy()
    h, w = out.shape[:2]
    bh, bw = int(h * 0.45), int(w * 0.45)  # Alanın ~%20-25'ini kapatır
    y = np.random.randint(0, max(1, h - bh))
    x = np.random.randint(0, max(1, w - bw))
    out[y:y+bh, x:x+bw] = 0
    return out

def degrade_rotation(img):
    h, w = img.shape[:2]
    angle = np.random.choice([-25, 25])
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

def degrade_low_res(img):
    h, w = img.shape[:2]
    small = cv2.resize(img, (14, 14), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

SCENARIOS = [
    ("1. Orijinal (Temiz)", lambda x: x),
    ("2. Zifiri Karanlık (-%75)", degrade_dark),
    ("3. Aşırı Parlama (Far)", degrade_glare),
    ("4. Hareket Bulanıklığı", degrade_motion_blur),
    ("5. Ağır Gürültü (Noise)", degrade_noise),
    ("6. Kısmi Kapanma (Çamur)", degrade_occlusion),
    ("7. Sert Dönme (±25°)", degrade_rotation),
    ("8. Uzak Mesafe (14x14)", degrade_low_res),
]

print("Model ve 1.000 rastgele test görseli yükleniyor...")
model = load_model(MODEL_PATH)
df = pd.read_csv(os.path.join(DATA_DIR, "Test.csv")).sample(SAMPLE_COUNT, random_state=42)

raw_images = []
y_true = []
for _, row in df.iterrows():
    img = cv2.imread(os.path.join(DATA_DIR, row["Path"]))
    if img is not None:
        raw_images.append(img)
        y_true.append(int(row["ClassId"]))
y_true = np.array(y_true)

results = []
sample_vis = []  # İlk fotoğrafın 8 halini görselleştirmek için

print("\n=== STRES TESTİ BAŞLIYOR ===")
for name, func in SCENARIOS:
    X_batch = []
    for idx, img in enumerate(raw_images):
        degraded = func(img)
        if idx == 0:
            sample_vis.append((name, cv2.cvtColor(degraded, cv2.COLOR_BGR2RGB)))
        processed = apply_clahe(degraded)
        resized = cv2.resize(processed, (IMG_SIZE, IMG_SIZE))
        X_batch.append(resized)

    X_batch = np.array(X_batch, dtype=np.float32) / 255.0
    preds = model.predict(X_batch, batch_size=128, verbose=0)
    acc = np.mean(np.argmax(preds, axis=1) == y_true) * 100
    results.append((name, acc))
    print(f"  {name:<28} -> Doğruluk: %{acc:.2f}")

# --- SONUÇ GRAFİĞİNİ KAYDET ---
fig = plt.figure(figsize=(15, 9))

# Üst kısım: Örnek bir levhanın 8 farklı bozulmuş hali
for i, (name, rgb_img) in enumerate(sample_vis):
    ax = plt.subplot(3, 4, i + 1)
    ax.imshow(rgb_img)
    ax.set_title(f"{name}\n(Başarı: %{results[i][1]:.1f})", fontsize=9, fontweight="bold")
    ax.axis("off")

# Alt kısım: Karşılaştırma Çubuk Grafiği
ax_bar = plt.subplot(3, 1, 3)
names = [r[0] for r in results]
accs = [r[1] for r in results]
colors = ["#2ecc71" if a >= 85 else "#f39c12" if a >= 60 else "#e74c3c" for a in accs]
bars = ax_bar.bar(names, accs, color=colors)
ax_bar.set_ylim(0, 110)
ax_bar.set_ylabel("Doğruluk (%)")
ax_bar.set_title("Ağır Koşullar Altında Model Dayanıklılık (Stres) Testi Sonuçları", fontsize=12, fontweight="bold")
plt.xticks(rotation=15, ha="right")

for bar, acc in zip(bars, accs):
    ax_bar.text(bar.get_x() + bar.get_width()/2, acc + 2, f"%{acc:.1f}", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("models/stres_testi_sonuclari.png", dpi=150)
print("\nRapor görseli kaydedildi: models/stres_testi_sonuclari.png")
plt.show()