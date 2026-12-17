"""
app.py — HelmGuard
Aplikasi demo: Deteksi Pelanggaran Penggunaan Helm Secara Real-Time Menggunakan YOLOv8
Jalankan:  streamlit run app.py
"""
import os
import glob
import shutil
import tempfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from detector import HelmDetector

MODEL_DIR = "models"
OUT_DIR = "outputs"
EVAL_DIR = "evaluasi"
os.makedirs(OUT_DIR, exist_ok=True)

st.set_page_config(page_title="HelmGuard", page_icon="🪖", layout="wide")


@st.cache_resource
def muat_detector(path):
    return HelmDetector(path, out_dir=OUT_DIR)


# ============================== SIDEBAR ==============================
st.sidebar.title("🪖 HelmGuard")
st.sidebar.caption("Deteksi Pelanggaran Helm — YOLOv8")

daftar_model = sorted(glob.glob(os.path.join(MODEL_DIR, "*.pt")))
if not daftar_model:
    st.error("File model belum ada. Taruh file **best.pt** hasil training ke folder `models/` "
             "(misalnya ganti nama menjadi `yolov8n_helm.pt`), lalu refresh halaman ini.")
    st.stop()

model_path = st.sidebar.selectbox("Model", daftar_model, format_func=os.path.basename)
conf = st.sidebar.slider("Confidence threshold", 0.10, 0.95, 0.50, 0.05)

imgsz = st.sidebar.select_slider("Ukuran input (imgsz)", options=[416, 640, 832, 1024], value=640,
                                 help="Lebih besar = objek kecil lebih terdeteksi, tapi lebih lambat.")
min_frames = st.sidebar.slider("Konfirmasi (frame)", 1, 15, 5,
                               help="Pengendara baru dihitung setelah kelasnya konsisten selama N frame. "
                                    "Mengurangi salah hitung saat label berkedip.")

det = muat_detector(model_path)
det.conf = conf
det.min_frames = min_frames
det.imgsz = imgsz

menu = st.sidebar.radio("Menu", [
    "🏠 Beranda",
    "🖼️ Deteksi Gambar",
    "🎞️ Deteksi Video",
    "📷 Webcam Real-Time",
    "📋 Riwayat Pelanggaran",
    "📊 Evaluasi Model",
])
st.sidebar.markdown("---")
st.sidebar.caption(f"Kelas model: {', '.join(det.names.values())}")
st.sidebar.caption("Miftahul Fala — Visi Komputer")


# ============================== BERANDA ==============================
if menu == "🏠 Beranda":
    st.title("🪖 HelmGuard")
    st.subheader("Deteksi Pelanggaran Penggunaan Helm pada Pengendara Sepeda Motor "
                 "Secara Real-Time Menggunakan YOLOv8")
    st.markdown("""
Sistem ini mendeteksi pengendara **berhelm** 🟩 dan **tanpa helm** 🟥 dari gambar, video,
maupun kamera secara langsung.

**Alur sistem:**
1. Input (gambar / video / webcam) dibaca per frame dengan **OpenCV**
2. Frame diproses model **YOLOv8** → bounding box, kelas, dan confidence
3. Deteksi disaring dengan **confidence threshold** dan **NMS**
4. **ByteTrack** memberi ID unik setiap pengendara agar pelanggar dihitung sekali
5. Pelanggar baru disimpan sebagai **crop gambar** dan dicatat di **log CSV**

Gunakan menu di sebelah kiri untuk mulai.
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("Model aktif", os.path.basename(model_path))
    c2.metric("Confidence threshold", f"{conf:.2f}")
    n_crop = len(glob.glob(os.path.join(OUT_DIR, "violations", "*.jpg")))
    c3.metric("Pelanggaran tercatat", n_crop)


# ============================== GAMBAR ==============================
elif menu == "🖼️ Deteksi Gambar":
    st.title("🖼️ Deteksi Gambar")
    file = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png"])
    if file:
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        hasil, info = det.proses(img.copy(), track=False, sumber="gambar")

        c1, c2 = st.columns(2)
        c1.image(img, channels="BGR", caption="Gambar asli", use_container_width=True)
        c2.image(hasil, channels="BGR", caption="Hasil deteksi", use_container_width=True)

        m1, m2 = st.columns(2)
        m1.metric("🟩 Berhelm", info["helm_frame"])
        m2.metric("🟥 Tanpa helm", info["tanpa_helm_frame"])

        ok, buf = cv2.imencode(".jpg", hasil)
        st.download_button("⬇️ Download hasil", buf.tobytes(),
                           file_name=f"hasil_{file.name.rsplit('.', 1)[0]}.jpg", mime="image/jpeg")


# ============================== VIDEO ==============================
elif menu == "🎞️ Deteksi Video":
    st.title("🎞️ Deteksi Video")
    file = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])
    if file:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix="." + file.name.rsplit(".", 1)[-1])
        tmp.write(file.read())
        tmp.close()

        c1, c2 = st.columns([1, 1])
        mulai = c1.button("▶️ Mulai deteksi", type="primary")
        c2.button("⏹️ Berhenti")   # menekan tombol apa pun menghentikan proses

        if mulai:
            det.reset()
            det.conf = conf
            cap = cv2.VideoCapture(tmp.name)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            fps_video = cap.get(cv2.CAP_PROP_FPS) or 25
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out_path = os.path.join(OUT_DIR, f"video_hasil_{datetime.now():%Y%m%d_%H%M%S}.mp4")
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_video, (W, H))

            layar = st.empty()
            progres = st.progress(0.0)
            m1, m2, m3 = st.columns(3)
            k1, k2, k3 = m1.empty(), m2.empty(), m3.empty()

            fps_list, i = [], 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    i += 1
                    hasil, info = det.proses(frame, track=True, sumber="video")
                    writer.write(hasil)
                    fps_list.append(info["fps"])
                    layar.image(hasil, channels="BGR", use_container_width=True)
                    progres.progress(min(i / total, 1.0))
                    k1.metric("🟥 Total pelanggar", info["total_pelanggar"])
                    k2.metric("🟩 Total berhelm", info["total_berhelm"])
                    k3.metric("⚡ FPS", f"{info['fps']:.1f}")
            finally:
                cap.release()
                writer.release()

            rata = sum(fps_list) / max(len(fps_list), 1)
            st.success(f"Selesai! {i} frame diproses — {len(det.id_pelanggar)} pelanggar, "
                       f"{len(det.id_berhelm)} berhelm, rata-rata {rata:.1f} FPS.")
            with open(out_path, "rb") as f:
                st.download_button("⬇️ Download video hasil", f.read(),
                                   file_name=os.path.basename(out_path), mime="video/mp4")


# ============================== WEBCAM ==============================
elif menu == "📷 Webcam Real-Time":
    st.title("📷 Webcam Real-Time")
    st.caption("Kamera laptop biasanya indeks 0. Kamera HP (DroidCam/Iriun) biasanya indeks 1 atau 2.")
    idx = st.number_input("Indeks kamera", min_value=0, max_value=5, value=0, step=1)
    nyala = st.toggle("Nyalakan kamera")

    if nyala:
        if not st.session_state.get("kamera_aktif"):
            det.reset()
            det.conf = conf
            st.session_state.kamera_aktif = True

        layar = st.empty()
        m1, m2, m3 = st.columns(3)
        k1, k2, k3 = m1.empty(), m2.empty(), m3.empty()

        cap = cv2.VideoCapture(int(idx))
        if not cap.isOpened():
            st.error("Kamera tidak bisa dibuka. Coba indeks kamera lain atau tutup aplikasi "
                     "lain yang sedang memakai kamera (Zoom, Meet, dll).")
        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    st.warning("Gagal membaca frame dari kamera.")
                    break
                hasil, info = det.proses(frame, track=True, sumber="webcam")
                layar.image(hasil, channels="BGR", use_container_width=True)
                k1.metric("🟥 Total pelanggar", info["total_pelanggar"])
                k2.metric("🟩 Total berhelm", info["total_berhelm"])
                k3.metric("⚡ FPS", f"{info['fps']:.1f}")
        finally:
            cap.release()
    else:
        st.session_state.kamera_aktif = False
        st.info("Aktifkan tombol **Nyalakan kamera** untuk mulai deteksi.")


# ============================== RIWAYAT ==============================
elif menu == "📋 Riwayat Pelanggaran":
    st.title("📋 Riwayat Pelanggaran")
    log_path = os.path.join(OUT_DIR, "log.csv")

    if os.path.exists(log_path):
        df = pd.read_csv(log_path)
        st.metric("Total pelanggaran tercatat", len(df))
        st.dataframe(df.iloc[::-1], use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download log CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name="log_pelanggaran.csv", mime="text/csv")

        st.subheader("Galeri pelanggar (terbaru)")
        crops = sorted(glob.glob(os.path.join(OUT_DIR, "violations", "*.jpg")), reverse=True)[:40]
        cols = st.columns(5)
        for i, p in enumerate(crops):
            cols[i % 5].image(p, caption=os.path.basename(p)[:15], use_container_width=True)

        st.markdown("---")
        if st.button("🗑️ Hapus semua riwayat"):
            shutil.rmtree(os.path.join(OUT_DIR, "violations"), ignore_errors=True)
            os.makedirs(os.path.join(OUT_DIR, "violations"), exist_ok=True)
            os.remove(log_path)
            st.rerun()
    else:
        st.info("Belum ada pelanggaran yang tercatat. Coba deteksi gambar, video, atau webcam dulu.")


# ============================== EVALUASI ==============================
elif menu == "📊 Evaluasi Model":
    st.title("📊 Evaluasi Model")
    st.caption("Hasil training & pengujian dari Google Colab (salin file dari Google Drive ke folder `evaluasi/`).")

    csv_path = os.path.join(EVAL_DIR, "perbandingan_model.csv")
    if os.path.exists(csv_path):
        st.subheader("Perbandingan model pada data test")
        st.dataframe(pd.read_csv(csv_path), use_container_width=True, hide_index=True)

    gambar = sorted(glob.glob(os.path.join(EVAL_DIR, "*.png")) + glob.glob(os.path.join(EVAL_DIR, "*.jpg")))
    if gambar:
        cols = st.columns(2)
        for i, p in enumerate(gambar):
            cols[i % 2].image(p, caption=os.path.basename(p), use_container_width=True)
    if not gambar and not os.path.exists(csv_path):
        st.info("Folder `evaluasi/` masih kosong. Salin `perbandingan_model.csv`, `results.png`, "
                "`confusion_matrix.png`, dan `PR_curve.png` dari Google Drive ke folder ini.")