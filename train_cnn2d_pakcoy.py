"""
Training CNN 2D — Deteksi Kesiapan Panen Pakcoy dari Foto Daun
================================================================
Dibuat agar 100% kompatibel dengan halaman "📸 Deteksi Siap Panen (CNN 2D)"
di app.py Smart Farming Pakcoy:
  - Input gambar di-resize ke 150x150, RGB, dinormalisasi /255.0
  - Output softmax; urutan kelas mengikuti urutan folder (alfabetis)
  - Model disimpan sebagai pakcoy_cnn2d.h5, siap diunggah di panel
    "Pakai model CNN 2D terlatih sendiri" pada app.py

STRUKTUR FOLDER YANG DIHARAPKAN
--------------------------------
dataset/
├── belum_panen/        (opsional, jika kamu punya)
│   ├── foto1.jpg
│   └── ...
├── mendekati_panen/
│   ├── foto1.jpg
│   └── ...
└── siap_panen/          (opsional, jika kamu punya)
    ├── foto1.jpg
    └── ...

Nama folder BEBAS, tapi urutan alfabetis folder itulah yang menentukan
urutan kelas di output model. Skrip ini akan mencetak urutan tersebut
di akhir training — salin persis ke kolom "Urutan label kelas sesuai
output softmax model" di app.py.

CARA PAKAI
----------
1. Susun foto-foto ke dalam folder per kelas seperti struktur di atas
   (letakkan di dalam folder `dataset/` satu level dengan skrip ini).
2. pip install -r requirements.txt   (tensorflow-cpu, dsb — sama seperti app.py)
3. python train_cnn2d_pakcoy.py
4. Ambil file pakcoy_cnn2d.h5 yang dihasilkan, unggah ke app.py.
"""

import os
import json
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight

# =========================================================
# KONFIGURASI
# =========================================================
DATASET_DIR = "dataset"          # folder berisi sub-folder per kelas
IMG_SIZE = (150, 150)            # HARUS 150x150 — sesuai app.py
BATCH_SIZE = 8                   # kecil karena dataset foto masih sedikit
EPOCHS = 40
SEED = 42
OUTPUT_MODEL = "pakcoy_cnn2d.h5"
VAL_SPLIT = 0.2

tf.random.set_seed(SEED)
np.random.seed(SEED)


def build_dataset(dataset_dir):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=VAL_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=VAL_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )
    return train_ds, val_ds


def build_cnn2d(n_classes):
    """Arsitektur CNN 2D sederhana — konsisten gaya dengan build_cnn() di app.py
    (Sequential + Dropout + softmax), disesuaikan untuk input citra 2D."""
    model = models.Sequential([
        layers.Rescaling(1.0 / 255, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),

        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),

        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compute_class_weights(train_ds, n_classes):
    """Sama seperti pendekatan class_weight='balanced' yang sudah dipakai
    app.py untuk Soil Condition — supaya kelas dengan foto lebih sedikit
    tidak terabaikan."""
    all_labels = []
    for _, y in train_ds.unbatch():
        all_labels.append(int(y.numpy()))
    all_labels = np.array(all_labels)
    classes = np.arange(n_classes)
    weights = compute_class_weight("balanced", classes=classes, y=all_labels)
    return dict(zip(classes.tolist(), weights.tolist()))


def main():
    dataset_path = pathlib.Path(DATASET_DIR)
    if not dataset_path.exists():
        raise SystemExit(
            f"Folder '{DATASET_DIR}/' tidak ditemukan. Buat folder ini, lalu isi "
            f"dengan sub-folder per kelas (mis. dataset/mendekati_panen/, "
            f"dataset/siap_panen/) berisi foto-foto daun Pakcoy."
        )

    train_ds, val_ds = build_dataset(str(dataset_path))
    class_names = train_ds.class_names
    n_classes = len(class_names)
    print(f"\nKelas terdeteksi ({n_classes}): {class_names}")
    print("-> Salin urutan ini ke kolom 'Urutan label kelas' di app.py:")
    print("   " + ", ".join(class_names) + "\n")

    class_weight = compute_class_weights(train_ds, n_classes)
    print(f"Class weights (menangani ketidakseimbangan data): {class_weight}\n")

    # Prefetch untuk kecepatan training
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(200).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    model = build_cnn2d(n_classes)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    loss, acc = model.evaluate(val_ds, verbose=0)
    print(f"\nAkurasi validasi akhir: {acc:.4f}  |  Loss validasi: {loss:.4f}")

    model.save(OUTPUT_MODEL)
    print(f"\nModel disimpan: {OUTPUT_MODEL}")

    # Simpan juga urutan kelas & riwayat training sebagai referensi
    with open("class_order.json", "w") as f:
        json.dump(class_names, f, indent=2, ensure_ascii=False)
    with open("training_history.json", "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    print("Selesai. Unggah pakcoy_cnn2d.h5 di halaman "
          "'📸 Deteksi Siap Panen (CNN 2D)' pada app.py.")


if __name__ == "__main__":
    main()
