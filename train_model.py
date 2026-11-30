import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# --- AYARLAR ---
DATA_DIR = "goruntuislemedataset"
IMG_SIZE = 48
NUM_CLASSES = 43
EPOCHS = 20
BATCH_SIZE = 64

os.makedirs("models", exist_ok=True)

def apply_clahe(img_bgr):
    """Web uygulamasındaki ön işleme ile birebir aynı (LAB uzayında CLAHE)"""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

def load_data(csv_name):
    csv_path = os.path.join(DATA_DIR, csv_name)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV bulunamadı: {csv_path}")

    df = pd.read_csv(csv_path)
    images = []
    labels = []
    total = len(df)

    print(f"\n{csv_name} yükleniyor ({total} görsel)...")
    for idx, row in df.iterrows():
        img_path = os.path.join(DATA_DIR, row["Path"])
        img = cv2.imread(img_path)
        if img is None:
            continue

        img = apply_clahe(img)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        images.append(img)
        labels.append(int(row["ClassId"]))

        if (idx + 1) % 5000 == 0 or (idx + 1) == total:
            print(f"  -> {idx + 1}/{total} görsel işlendi...")

    if len(images) == 0:
        raise ValueError(f"{csv_name} içinden hiç görsel okunamadı! Klasör yollarını kontrol et.")

    X = np.array(images, dtype=np.float32) / 255.0
    y = to_categorical(np.array(labels), NUM_CLASSES)
    return X, y

# 1. VERİLERİ YÜKLE
X_train_full, y_train_full = load_data("Train.csv")
X_test, y_test = load_data("Test.csv")

# Eğitim verisini %85 Eğitim, %15 Doğrulama olarak böl
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.15,
    random_state=42,
    stratify=y_train_full.argmax(axis=1)
)
print(f"\nHazır! Eğitim: {len(X_train)} | Doğrulama: {len(X_val)} | Test: {len(X_test)}")

# 2. CNN MODEL MİMARİSİ (Keras 3 uyumlu)
model = Sequential([
    Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    Conv2D(32, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    Conv2D(32, (3, 3), activation="relu", padding="same"),
    MaxPooling2D((2, 2)),
    Dropout(0.2),

    Conv2D(64, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    Conv2D(64, (3, 3), activation="relu", padding="same"),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    Conv2D(128, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.3),

    Flatten(),
    Dense(256, activation="relu"),
    BatchNormalization(),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# 3. EĞİTİMİ BAŞLAT
callbacks = [
    ModelCheckpoint("models/traffic_cnn.keras", monitor="val_accuracy", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks
)

# 4. TEST SETİ BAŞARISINI ÖLÇ
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n>>> TEST DOĞRULUĞU ({len(X_test)} görsel): %{test_acc * 100:.2f} <<<")

# 5. RAPOR İÇİN GRAFİKLERİ KAYDET
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Eğitim")
plt.plot(history.history["val_accuracy"], label="Doğrulama")
plt.title("Model Doğruluğu (Accuracy)")
plt.xlabel("Epoch")
plt.ylabel("Doğruluk")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Eğitim")
plt.plot(history.history["val_loss"], label="Doğrulama")
plt.title("Model Kaybı (Loss)")
plt.xlabel("Epoch")
plt.ylabel("Kayıp")
plt.legend()

plt.tight_layout()
plt.savefig("models/egitim_grafigi.png", dpi=150)
plt.close()
print("Model (models/traffic_cnn.keras) ve grafik (models/egitim_grafigi.png) kaydedildi!")