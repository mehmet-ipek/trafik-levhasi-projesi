import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from ultralytics import YOLO

# --- AYARLAR ---
DATA_DIR = "goruntuislemedataset"
YOLO_WEIGHTS = "runs/classify/models/yolo11n_cls/weights/best.pt"
OUT_DIR = "models/yolo_test_sonuclari"  # CNN grafiklerine dokunmaz
IMG_SIZE = 64
BATCH_SIZE = 128

os.makedirs(OUT_DIR, exist_ok=True)

# 43 Sınıfın Türkçe İsimleri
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

def predict_batch(model, bgr_images):
    """BGR görsel listesini batch halinde YOLO11n-cls ile tahmin eder."""
    preds, confs = [], []
    for i in range(0, len(bgr_images), BATCH_SIZE):
        batch = bgr_images[i:i + BATCH_SIZE]
        results = model.predict(batch, imgsz=IMG_SIZE, verbose=False)
        for r in results:
            top1_idx = int(r.probs.top1)
            cls_id = int(model.names[top1_idx])  # '00'..'42' -> 0..42
            preds.append(cls_id)
            confs.append(float(r.probs.top1conf))
    return np.array(preds), np.array(confs)

# --- 1. MODELİ VE TEST VERİSİNİ YÜKLE ---
print("YOLO11n-cls modeli yükleniyor...")
model = YOLO(YOLO_WEIGHTS)

test_df = pd.read_csv(os.path.join(DATA_DIR, "Test.csv"))
images_bgr = []
y_true = []

print(f"Test görselleri okunuyor ({len(test_df)} görsel)...")
for idx, row in test_df.iterrows():
    img_path = os.path.join(DATA_DIR, row["Path"])
    img = cv2.imread(img_path)
    if img is None:
        continue
    images_bgr.append(img)
    y_true.append(int(row["ClassId"]))

y_true = np.array(y_true)

# --- 2. TAM TEST SETİ TAHMİNİ ---
print("12.630 test görseli üzerinde tahmin yapılıyor...")
y_pred, y_conf = predict_batch(model, images_bgr)

dogru = np.sum(y_true == y_pred)
yanlis = len(y_true) - dogru
acc = (dogru / len(y_true)) * 100

print("\n" + "=" * 50)
print(f"YOLO11n-cls TEST SONUCU: %{acc:.2f} ({dogru} Doğru / {yanlis} Yanlış)")
print("=" * 50)

# En İyi ve En Zayıf Sınıflar (F1-Score)
report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
f1_scores = [(int(k), v["f1-score"], int(v["support"])) for k, v in report.items() if k.isdigit()]
f1_scores.sort(key=lambda x: x[1], reverse=True)

print("\nEn Başarılı 5 Sınıf (F1-Score):")
for cid, f1, sup in f1_scores[:5]:
    print(f"  - {CLASS_NAMES[cid]} (Sınıf {cid}): %{f1*100:.2f} ({sup} görsel)")

print("\nEn Zorlanılan 5 Sınıf (F1-Score):")
for cid, f1, sup in f1_scores[-5:]:
    print(f"  - {CLASS_NAMES[cid]} (Sınıf {cid}): %{f1*100:.2f} ({sup} görsel)")

# En Sık Karıştırılan Çiftler
cm = confusion_matrix(y_true, y_pred)
cm_no_diag = cm.copy()
np.fill_diagonal(cm_no_diag, 0)
flat_indices = np.argsort(cm_no_diag.ravel())[::-1][:5]

print("\nEn Sık Karıştırılan 5 Sınıf Çifti:")
for flat_idx in flat_indices:
    r, c = divmod(flat_idx, cm.shape[1])
    if cm_no_diag[r, c] > 0:
        print(f"  - Gerçek: {CLASS_NAMES[r]}  -->  Tahmin: {CLASS_NAMES[c]} ({cm_no_diag[r, c]} kez)")

# --- GÖRSEL 1: CONFUSION MATRIX ---
plt.figure(figsize=(16, 14))
sns.heatmap(cm, cmap="Blues", xticklabels=range(43), yticklabels=range(43), cbar=True)
plt.title(f"YOLO11n-cls Karmaşıklık Matrisi (Test Doğruluğu: %{acc:.2f})", fontsize=15)
plt.xlabel("Tahmin Edilen Sınıf")
plt.ylabel("Gerçek Sınıf")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "yolo_confusion_matrix.png"), dpi=150)
plt.close()

# --- GÖRSEL 2: RASTGELE 12 TEST ÖRNEĞİ ---
np.random.seed(42)
sample_idxs = np.random.choice(len(images_bgr), 12, replace=False)
fig, axes = plt.subplots(3, 4, figsize=(14, 10))
for ax, idx in zip(axes.ravel(), sample_idxs):
    ax.imshow(cv2.cvtColor(images_bgr[idx], cv2.COLOR_BGR2RGB))
    is_ok = (y_true[idx] == y_pred[idx])
    color = "green" if is_ok else "red"
    ax.set_title(f"Gerçek: {CLASS_NAMES[y_true[idx]]}\nTahmin: {CLASS_NAMES[y_pred[idx]]} (%{y_conf[idx]*100:.1f})",
                 color=color, fontsize=9)
    ax.axis("off")
plt.suptitle("YOLO11n-cls — Rastgele 12 Test Görseli Tahminleri", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "yolo_test_ornekleri.png"), dpi=150)
plt.close()

# --- GÖRSEL 3: EN ZORLU 12 HATA (Yüksek Güvenle Yanılınanlar) ---
wrong_idxs = np.where(y_true != y_pred)[0]
wrong_sorted = wrong_idxs[np.argsort(y_conf[wrong_idxs])[::-1]][:12]
fig, axes = plt.subplots(3, 4, figsize=(14, 10))
for ax, idx in zip(axes.ravel(), wrong_sorted):
    ax.imshow(cv2.cvtColor(images_bgr[idx], cv2.COLOR_BGR2RGB))
    ax.set_title(f"Gerçek: {CLASS_NAMES[y_true[idx]]}\nTahmin: {CLASS_NAMES[y_pred[idx]]} (%{y_conf[idx]*100:.1f})",
                 color="red", fontsize=9)
    ax.axis("off")
plt.suptitle("YOLO11n-cls — Yüksek Güvenle Yanılınan En Zorlu 12 Görsel", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "yolo_en_zor_hatalar.png"), dpi=150)
plt.close()

# --- 3. DAYANIKLILIK (STRES) TESTİ (1.000 GÖRSEL) ---
print("\n8 Senaryolu Dayanıklılık (Stres) Testi başlıyor (1.000 görsel)...")
np.random.seed(42)
stress_idxs = np.random.choice(len(images_bgr), 1000, replace=False)
stress_imgs = [images_bgr[i] for i in stress_idxs]
stress_y = y_true[stress_idxs]

def tf_dark(img):
    return np.clip(img.astype(np.float32) * 0.25, 0, 255).astype(np.uint8)

def tf_glare(img):
    return np.clip(img.astype(np.float32) * 1.8 + 60, 0, 255).astype(np.uint8)

def tf_motion_blur(img):
    k = np.zeros((7, 7), dtype=np.float32)
    k[3, :] = 1.0 / 7.0
    return cv2.filter2D(img, -1, k)

def tf_noise(img):
    noise = np.random.normal(0, 35, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def tf_occlusion(img):
    out = img.copy()
    h, w = out.shape[:2]
    oh, ow = int(h * 0.42), int(w * 0.42)
    y1, x1 = int(h * 0.40), int(w * 0.15)
    out[y1:y1 + oh, x1:x1 + ow] = 0
    return out

def tf_rotate(img):
    h, w = img.shape[:2]
    angle = 25 if np.random.rand() > 0.5 else -25
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

def tf_lowres(img):
    h, w = img.shape[:2]
    small = cv2.resize(img, (14, 14), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

scenarios = [
    ("1. Orijinal (Temiz)", lambda x: x),
    ("2. Zifiri Karanlık (-%75)", tf_dark),
    ("3. Aşırı Parlama (Far)", tf_glare),
    ("4. Hareket Bulanıklığı", tf_motion_blur),
    ("5. Ağır Gürültü (Noise)", tf_noise),
    ("6. Kısmi Kapanma (Çamur)", tf_occlusion),
    ("7. Sert Dönme (±25°)", tf_rotate),
    ("8. Uzak Mesafe (14x14)", tf_lowres),
]

stress_results = []
sample_visuals = []
demo_img = stress_imgs[0]

for name, fn in scenarios:
    mod_imgs = [fn(im) for im in stress_imgs]
    preds, _ = predict_batch(model, mod_imgs)
    sc_acc = np.mean(preds == stress_y) * 100
    stress_results.append((name, sc_acc))
    sample_visuals.append((name, sc_acc, fn(demo_img)))
    print(f"  -> {name:<28}: %{sc_acc:.1f}")

# --- GÖRSEL 4: STRES TESTİ GRAFİĞİ ---
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.3])

for i, (name, sc_acc, vis_img) in enumerate(sample_visuals):
    ax = fig.add_subplot(gs[i // 4, i % 4])
    ax.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{name}\n(Başarı: %{sc_acc:.1f})", fontsize=9, fontweight="bold")
    ax.axis("off")

ax_bar = fig.add_subplot(gs[2, :])
names = [x[0] for x in stress_results]
vals = [x[1] for x in stress_results]
colors = ["#2ecc71" if v >= 85 else "#f39c12" if v >= 65 else "#e74c3c" for v in vals]
bars = ax_bar.bar(names, vals, color=colors)
ax_bar.set_ylim(0, 110)
ax_bar.set_ylabel("Doğruluk (%)")
ax_bar.set_title("YOLO11n-cls — Ağır Koşullar Altında Dayanıklılık (Stres) Testi Sonuçları", fontweight="bold")
plt.xticks(rotation=18, ha="right", fontsize=9)
for bar, v in zip(bars, vals):
    ax_bar.text(bar.get_x() + bar.get_width() / 2, v + 2, f"%{v:.1f}", ha="center", fontweight="bold", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "yolo_stres_testi_sonuclari.png"), dpi=150)
plt.close()

print(f"\nTüm YOLO testleri tamamlandı! 4 grafik '{OUT_DIR}/' klasörüne kaydedildi.")