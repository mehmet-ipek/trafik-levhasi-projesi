import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

# --- AYARLAR ---
DATA_DIR = "goruntuislemedataset"
YOLO_WEIGHTS = "runs/classify/models/yolo11n_cls/weights/best.pt"
OUT_DIR = "models/yolo_test_sonuclari"
IMG_SIZE = 64
BATCH_SIZE = 128

os.makedirs(OUT_DIR, exist_ok=True)

def predict_batch(model, bgr_images):
    preds = []
    for i in range(0, len(bgr_images), BATCH_SIZE):
        batch = bgr_images[i:i + BATCH_SIZE]
        results = model.predict(batch, imgsz=IMG_SIZE, verbose=False)
        for r in results:
            top1_idx = int(r.probs.top1)
            preds.append(int(model.names[top1_idx]))
    return np.array(preds)

# --- EKSTREM BOZULMA FONKSİYONLARI ---
def tf_night_rain_blur(img):
    # 1. Gece (-%70 parlaklık)
    out = np.clip(img.astype(np.float32) * 0.30, 0, 255).astype(np.uint8)
    # 2. Yağmur çizgileri
    h, w = out.shape[:2]
    for _ in range(18):
        x = np.random.randint(0, w)
        y = np.random.randint(0, h)
        cv2.line(out, (x, y), (x + 2, y + 8), (180, 180, 180), 1)
    # 3. Hareket bulanıklığı
    k = np.zeros((7, 7), dtype=np.float32)
    k[3, :] = 1.0 / 7.0
    return cv2.filter2D(out, -1, k)

def tf_heavy_fog(img):
    # %75 yoğun beyaz-gri sis perdesi + bulanıklık
    fog = np.full_like(img, 215)
    out = cv2.addWeighted(img, 0.25, fog, 0.75, 0)
    return cv2.GaussianBlur(out, (5, 5), 0)

def tf_perspective(img):
    # Yandan çok sert bakış açısı (Perspektif çarpıtma)
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    dst = np.float32([[w * 0.25, h * 0.08], [w * 0.95, 0], [w * 0.15, h * 0.92], [w, h]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

def tf_heavy_mud(img):
    # Çift bloklu ağır çamur/engel kapanması
    out = img.copy()
    h, w = out.shape[:2]
    out[int(h*0.15):int(h*0.55), int(w*0.10):int(w*0.48)] = (25, 35, 45)
    out[int(h*0.50):int(h*0.88), int(w*0.45):int(w*0.85)] = (20, 30, 40)
    return out

def tf_salt_pepper(img):
    # %20 oranında Tuz ve Biber (Sensör bozulması)
    out = img.copy()
    prob = 0.20
    rnd = np.random.rand(*out.shape[:2])
    out[rnd < prob / 2] = 0
    out[rnd > 1 - prob / 2] = 255
    return out

def tf_ultra_lowres(img):
    # 8x8 piksele düşürüp geri büyütme
    h, w = img.shape[:2]
    small = cv2.resize(img, (8, 8), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

def tf_broken_cam(img):
    # Ağır JPEG sıkıştırma (kalite=5) + renk kayması
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
    hsv[:, :, 0] = (hsv[:, :, 0] + 45) % 180
    shifted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    _, enc = cv2.imencode(".jpg", shifted, [int(cv2.IMWRITE_JPEG_QUALITY), 5])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)

def tf_dark_extreme_rot(img):
    # Zifiri karanlık (-%85) + ±40 derece sert dönme
    dark = np.clip(img.astype(np.float32) * 0.15, 0, 255).astype(np.uint8)
    h, w = dark.shape[:2]
    angle = 40 if np.random.rand() > 0.5 else -40
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(dark, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

# --- VERİ VE MODEL YÜKLEME ---
print("YOLO11n-cls yükleniyor...")
model = YOLO(YOLO_WEIGHTS)

test_df = pd.read_csv(os.path.join(DATA_DIR, "Test.csv"))
np.random.seed(42)
sample_df = test_df.sample(n=1000, random_state=42)

images_bgr, y_true = [], []
for _, row in sample_df.iterrows():
    img = cv2.imread(os.path.join(DATA_DIR, row["Path"]))
    if img is not None:
        images_bgr.append(img)
        y_true.append(int(row["ClassId"]))
y_true = np.array(y_true)

scenarios = [
    ("1. Gece + Yağmur + Blur", tf_night_rain_blur),
    ("2. Yoğun Sis (%75)", tf_heavy_fog),
    ("3. Sert Perspektif", tf_perspective),
    ("4. Ağır Çamur (Çift Engel)", tf_heavy_mud),
    ("5. Tuz & Biber (%20)", tf_salt_pepper),
    ("6. Ekstrem Uzak (8x8)", tf_ultra_lowres),
    ("7. Bozuk Kamera (JPEG+Renk)", tf_broken_cam),
    ("8. Karanlık(-%85) + ±40°", tf_dark_extreme_rot),
]

print("\n🔥 YOLO11n-cls EKSTREM (KABUS) TESTİ BAŞLIYOR (1.000 Görsel)...\n")
results_list = []
visuals = []
demo_img = images_bgr[0]

for name, fn in scenarios:
    mod_imgs = [fn(im) for im in images_bgr]
    preds = predict_batch(model, mod_imgs)
    acc = np.mean(preds == y_true) * 100
    results_list.append((name, acc))
    visuals.append((name, acc, fn(demo_img)))
    print(f"  -> {name:<28}: %{acc:.1f}")

# --- GRAFİĞİ KAYDET ---
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.3])

for i, (name, acc, vis_img) in enumerate(visuals):
    ax = fig.add_subplot(gs[i // 4, i % 4])
    ax.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{name}\n(Başarı: %{acc:.1f})", fontsize=9, fontweight="bold")
    ax.axis("off")

ax_bar = fig.add_subplot(gs[2, :])
names = [x[0] for x in results_list]
vals = [x[1] for x in results_list]
colors = ["#2ecc71" if v >= 70 else "#f39c12" if v >= 40 else "#e74c3c" for v in vals]
bars = ax_bar.bar(names, vals, color=colors)
ax_bar.set_ylim(0, 110)
ax_bar.set_ylabel("Doğruluk (%)")
ax_bar.set_title("YOLO11n-cls — Ekstrem (Kabus) Koşullar Testi", fontweight="bold")
plt.xticks(rotation=18, ha="right", fontsize=9)
for bar, v in zip(bars, vals):
    ax_bar.text(bar.get_x() + bar.get_width() / 2, v + 2, f"%{v:.1f}", ha="center", fontweight="bold", fontsize=9)

plt.tight_layout()
save_path = os.path.join(OUT_DIR, "yolo_ekstrem_stres_testi.png")
plt.savefig(save_path, dpi=150)
plt.close()

print(f"\nTest bitti! Grafik kaydedildi: {save_path}")