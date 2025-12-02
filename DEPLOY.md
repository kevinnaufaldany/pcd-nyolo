# Klasifikasi Daun Monstera 🌿

Aplikasi web untuk klasifikasi jenis daun Monstera menggunakan YOLOv8.

## 🌱 Jenis Daun yang Dapat Dideteksi

- **Monstera Acuminata**
- **Monstera Adansonii**
- **Monstera Esqueleto**

## 🚀 Fitur

- **Mode Original**: Klasifikasi langsung tanpa preprocessing
- **Mode Segmentasi**: Segmentasi HSV + Morfologi sebelum klasifikasi

## 📦 Instalasi Lokal

### 1. Clone Repository

```bash
git clone https://github.com/kevinnaufaldany/pcd-nyolo.git
cd pcd-nyolo
```

### 2. Buat Virtual Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi

```bash
streamlit run app.py
```

## ☁️ Deploy ke Streamlit Cloud

### Langkah 1: Push ke GitHub

Pastikan semua file sudah di-push ke repository GitHub:

```bash
git add .
git commit -m "Add Streamlit app"
git push origin main
```

### Langkah 2: Deploy di Streamlit Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io)
2. Login dengan akun GitHub
3. Klik **"New app"**
4. Pilih repository: `kevinnaufaldany/pcd-nyolo`
5. Branch: `main`
6. Main file path: `app.py`
7. Klik **"Deploy!"**

### Langkah 3: Tunggu Deployment

- Streamlit Cloud akan menginstall dependencies dari `requirements.txt`
- File `packages.txt` berisi system dependencies untuk OpenCV
- Proses deployment memakan waktu 2-5 menit

## 📁 Struktur Project

```
pcd_nyolo/
├── app.py                  # Aplikasi Streamlit utama
├── requirements.txt        # Python dependencies
├── packages.txt           # System dependencies (untuk Streamlit Cloud)
├── .streamlit/
│   └── config.toml        # Konfigurasi Streamlit
├── runs/
│   └── classify/
│       ├── yolo_original/
│       │   └── weights/
│       │       └── best.pt    # Model untuk mode Original
│       └── yolo_segmented/
│           └── weights/
│               └── best.pt    # Model untuk mode Segmentasi
├── segment_single.py      # Tool segmentasi gambar tunggal
├── segment_folder.py      # Tool segmentasi batch folder
└── ...
```

## ⚠️ Catatan Penting untuk Deploy

### Model Files

Model YOLO (`best.pt`) berukuran besar. Ada beberapa opsi:

**Opsi 1: Upload ke Repository (jika < 100MB)**

- Pastikan file model sudah di-commit ke repository

**Opsi 2: Gunakan Git LFS (jika > 100MB)**

```bash
git lfs install
git lfs track "*.pt"
git add .gitattributes
git add runs/classify/*/weights/best.pt
git commit -m "Add models with LFS"
git push
```

**Opsi 3: Host model di tempat lain**

- Upload ke Google Drive, Hugging Face, atau S3
- Modifikasi `app.py` untuk download model saat startup

## 🔧 Konfigurasi

### HSV Parameters (Segmentasi)

Edit di `app.py` class `SegmentationProcessor`:

```python
self.lower_green = np.array([35, 40, 40])   # Lower HSV
self.upper_green = np.array([90, 255, 255]) # Upper HSV
self.min_area = 500                          # Minimum area
```

## 📝 License

MIT License

## 👨‍💻 Author

Kevin Naufal Dany
