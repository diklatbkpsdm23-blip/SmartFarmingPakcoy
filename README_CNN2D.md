# 📸 Deteksi Kesiapan Panen dari Foto Daun Pakcoy — Model Terlatih

Model klasifikasi untuk halaman **"Deteksi Siap Panen (CNN 2D)"** di
Smart Farming Pakcoy, dilatih dari foto asli kebun kamu (2 kelas:
`belum_panen`, `mendekati_panen`). **Sudah terlatih dan siap pakai** —
tinggal `streamlit run app.py`, tidak perlu langkah tambahan.

## Apa yang sebenarnya terjadi (biar transparan)

Halaman CNN 2D di app.py aslinya dirancang untuk model **Keras CNN
(`.h5`)**. Saya tidak bisa melatih CNN Keras di sini karena sandbox saya
tidak punya TensorFlow terpasang dan tidak ada akses internet untuk
menginstalnya. Daripada menyerahkan file kosong atau berhenti, saya melatih
**classifier scikit-learn sungguhan** dari fitur warna & tekstur daun
(histogram Hue/Saturation, cakupan area hijau, kekasaran tekstur) yang
diekstrak dari 121 foto asli kamu — ini bukan CNN piksel-mentah, tapi
model yang benar-benar dilatih & divalidasi, bukan aturan hardcode.

`app.py` sudah saya sambungkan supaya otomatis pakai model ini
(`pakcoy_cnn2d_sklearn.pkl`). Kalau nanti kamu jalankan `train_cnn2d_pakcoy.py`
di komputer yang punya TensorFlow dan taruh `pakcoy_cnn2d.h5` di folder yang
sama, `app.py` otomatis pindah pakai CNN itu (prioritas lebih tinggi) —
tidak perlu ubah kode.

## Data & hasil evaluasi

| Kelas | Jumlah foto asli (setelah dibuang duplikat) |
|---|---|
| `belum_panen` (dari "Masa Pertumbuhan") | 102 |
| `mendekati_panen` (dari "mendekati panen", termasuk versi cermin) | 19 |

Model dipilih otomatis dari 3 kandidat (Logistic Regression, SVM-RBF,
Random Forest) lewat **5-fold cross-validation** — bukan angka dari satu
kali coba. Yang menang: **SVM (RBF kernel)**.

- **F1-macro cross-validation: 0.897** (rata-rata 5 fold, std 0.075)
- **Akurasi holdout 20%: 88%** — tapi kelas `mendekati_panen` cuma ada
  4 foto di holdout itu, jadi angka precision/recall kelas ini (0.60/0.75)
  masih kasar dan gampang berubah dengan foto baru.

**Realistis:** dengan 19 foto untuk `mendekati_panen`, model ini cukup
untuk demo/prototipe dan sudah lebih baik dari heuristik warna hardcode,
tapi belum untuk keputusan panen yang kritikal. Tambah foto (terutama
kelas minoritas) akan langsung meningkatkan keandalannya.

## ⚠️ Baru 2 kelas, bukan 3 — "Siap Panen" belum ada datanya

Kedua arsip yang kamu unggah (`Masa_Pertumbuhan.rar`, `mendekati_panen.rar`)
tidak menyertakan foto untuk kelas "Siap Panen" (daun sudah lebar & rimbun
penuh siap dipanen). Saya tidak membuat foto rekaan untuk kelas ini — model
dari foto palsu tidak akan mengenali kondisi sungguhan, jadi itu hanya
menyesatkan. Kalau kamu punya/bisa ambil foto untuk kelas ini:

1. Ekstrak `dataset_pakcoy_foto.zip`, tambah folder `dataset/siap_panen/`
   berisi foto-fotonya.
2. Jalankan ulang: `python train_sklearn.py`
3. Model otomatis jadi 3 kelas — `app.py` membaca label baru dari
   `class_order.json` secara otomatis, tidak perlu edit kode.

## Isi paket ini

| File | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit lengkap, halaman CNN 2D otomatis pakai model bawaan |
| `pakcoy_cnn2d_sklearn.pkl` | **Model terlatih** (SVM + fitur warna/tekstur) — siap pakai |
| `class_order.json` | Urutan label kelas, dibaca otomatis oleh `app.py` |
| `pakcoy_features.py` | Modul ekstraksi fitur, dipakai bersama oleh training & app |
| `train_sklearn.py` | Skrip training (scikit-learn) — jalankan ulang kalau tambah data |
| `train_cnn2d_pakcoy.py` | Skrip training CNN Keras asli — untuk dipakai nanti kalau sudah ada TensorFlow |
| `requirements.txt` | Dependency aplikasi (tidak berubah) |
| `dataset_pakcoy_foto.zip` | Foto asli kamu, sudah dibersihkan & disusun per kelas |

## Cara jalan sekarang

```bash
pip install -r requirements.txt
streamlit run app.py
```

Buka halaman **"📸 Deteksi Siap Panen (CNN 2D)"** — akan langsung muncul
notifikasi hijau menandakan model bawaan aktif, dan prediksi foto memakai
model terlatih ini, bukan lagi heuristik warna.

Bagian lain `app.py` (Dashboard, Eksplorasi Data, Model AI sensor,
Monitoring Realtime) **tidak diubah** — hanya halaman CNN 2D yang disentuh.
