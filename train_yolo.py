import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
from ultralytics import YOLO

# --- AYARLAR ---
DATA_DIR = "goruntuislemedataset"
YOLO_DATA_DIR = "yolo_dataset"   # Orijinal veri setine dokunmaz
OUTPUT_PROJECT = "models"        # Mevcut models/ klasörünün içine ayrı alt klasör açar
OUTPUT_NAME = "yolo11n_cls"      # Çıktılar: models/yolo11n_cls/weights/best.pt
EPOCHS = 15
IMG_SIZE = 48
BATCH_SIZE = 64

def copy_or_link(src, dst):
    """Windows NTFS'te ekstra disk alanı harcamadan hardlink oluşturur, olmazsa kopyalar."""
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)

def prepare_yolo_dataset():
    """GTSRB CSV yapısını Ultralytics sınıflandırma (train/val/test) klasör yapısına çevirir."""
    if os.path.exists(os.path.join(YOLO_DATA_DIR, "test")):
        print(f"'{YOLO_DATA_DIR}' zaten hazır, veri hazırlama adımı atlanıyor.")
        return

    print("YOLO11n-cls için veri seti hazırlanıyor (orijinal dosyalar korunuyor)...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "Train.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "Test.csv"))

    # CNN ile birebir aynı %85 Eğitim / %15 Doğrulama bölünmesi
    tr_df, val_df = train_test_split(
        train_df,
        test_size=0.15,
        random_state=42,
        stratify=train_df["ClassId"]
    )

    splits = {"train": tr_df, "val": val_df, "test": test_df}
    for split_name, df in splits.items():
        print(f"  -> {split_name} hazırlanıyor ({len(df)} görsel)...")
        for idx, row in df.iterrows():
            cls_id = str(int(row["ClassId"])).zfill(2)  # 00, 01, ..., 42
            src_path = os.path.join(DATA_DIR, row["Path"])
            if not os.path.exists(src_path):
                continue

            dst_dir = os.path.join(YOLO_DATA_DIR, split_name, cls_id)
            os.makedirs(dst_dir, exist_ok=True)
            dst_path = os.path.join(dst_dir, f"{idx}_{os.path.basename(src_path)}")
            copy_or_link(src_path, dst_path)

    print("YOLO veri seti hazır!\n")

if __name__ == "__main__":
    # 1. Veri setini hazırla
    prepare_yolo_dataset()

    # 2. YOLO11n-cls modelini yükle (ilk çalıştırmada ~5.5 MB otomatik iner)
    model = YOLO("yolo11n-cls.pt")

    # 3. Eğitimi başlat (mevcut CNN dosyalarına kesinlikle dokunmaz)
    model.train(
        data=YOLO_DATA_DIR,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        project=OUTPUT_PROJECT,
        name=OUTPUT_NAME,
        exist_ok=True,
        patience=5,
        workers=2
    )

    # 4. En iyi ağırlıklarla 12.630 görsellik TEST setini değerlendir
    best_model_path = os.path.join(OUTPUT_PROJECT, OUTPUT_NAME, "weights", "best.pt")
    best_model = YOLO(best_model_path)
    metrics = best_model.val(data=YOLO_DATA_DIR, split="test", imgsz=IMG_SIZE)

    print("\n==========================================")
    print(f"ÖZEL CNN TEST DOĞRULUĞU     : %98.39")
    print(f"YOLO11n-cls TEST DOĞRULUĞU  : %{metrics.top1 * 100:.2f}")
    print(f"YOLO Model Konumu           : {best_model_path}")
    print("==========================================")