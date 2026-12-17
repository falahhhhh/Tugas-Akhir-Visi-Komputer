# HelmGuard — Deteksi Pelanggaran Helm (YOLOv8 + Streamlit)

## Struktur
```
helmguard/
├── app.py            aplikasi Streamlit (UI)
├── detector.py       deteksi + tracking + pencatatan pelanggaran
├── requirements.txt
├── models/           taruh best.pt di sini
├── evaluasi/         grafik & CSV hasil evaluasi dari Colab
├── samples/          gambar/video contoh untuk demo
└── outputs/          (otomatis) crop pelanggar, log.csv, video hasil
```

## Cara menjalankan (Windows)
1. Install Python 3.11 (centang "Add Python to PATH").
2. Buka terminal di folder `helmguard`, lalu:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. (Opsional, agar pakai GPU NVIDIA)
   ```
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 --force-reinstall
   python -c "import torch; print(torch.cuda.is_available())"
   ```
4. Taruh `best.pt` ke folder `models/` (mis. `yolov8n_helm.pt`).
5. Jalankan:
   ```
   streamlit run app.py
   ```
   Browser akan terbuka di http://localhost:8501
