"""
detector.py
Logika deteksi helm: YOLOv8 + tracking ByteTrack + pencatatan pelanggaran.
"""
import os
import csv
import time
from datetime import datetime

import cv2
from ultralytics import YOLO

HIJAU = (0, 200, 0)   # pakai helm   (format warna OpenCV = BGR)
MERAH = (0, 0, 255)   # tanpa helm


class HelmDetector:
    def __init__(self, model_path, conf=0.5, imgsz=416, out_dir="outputs"):
        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLO(model_path)
        self.names = self.model.names
        self.no_helm_id = self._cari_kelas_tanpa_helm()

        self.out_dir = out_dir
        self.crop_dir = os.path.join(out_dir, "violations")
        self.log_path = os.path.join(out_dir, "log.csv")
        os.makedirs(self.crop_dir, exist_ok=True)

        self.id_pelanggar = set()
        self.id_berhelm = set()
        self.riwayat = {}        # id -> {kelas: jumlah frame}
        self.min_frames = 5      # pelanggar baru dihitung setelah konsisten N frame

    # ------------------------------------------------------------------
    def _cari_kelas_tanpa_helm(self):
        """Cari id kelas 'tanpa helm' dari nama kelas model (mis. 'Without Helmet')."""
        for k, v in self.names.items():
            n = v.lower().replace("-", " ").replace("_", " ")
            if "without" in n or n.startswith("no"):
                return k
        return list(self.names.keys())[-1]

    def reset(self):
        """Kosongkan counter & tracker (dipanggil setiap mulai video / webcam baru)."""
        self.id_pelanggar = set()
        self.id_berhelm = set()
        self.riwayat = {}
        self.model = YOLO(self.model_path)   # memuat ulang = tracker kembali kosong

    # ------------------------------------------------------------------
    def _catat_pelanggaran(self, frame_asli, box, tid, cls, conf, sumber):
        x1, y1, x2, y2 = box
        waktu = datetime.now()
        nama_file = f"{waktu:%Y%m%d_%H%M%S_%f}_{sumber}_id{tid if tid is not None else '-'}.jpg"
        crop = frame_asli[max(0, y1):y2, max(0, x1):x2]
        if crop.size:
            cv2.imwrite(os.path.join(self.crop_dir, nama_file), crop)

        baru = not os.path.exists(self.log_path)
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if baru:
                w.writerow(["waktu", "sumber", "id", "kelas", "confidence", "file_crop"])
            w.writerow([f"{waktu:%Y-%m-%d %H:%M:%S}", sumber,
                        tid if tid is not None else "-",
                        self.names[cls], round(float(conf), 3), nama_file])

    # ------------------------------------------------------------------
    def proses(self, frame, track=True, sumber="gambar"):
        """
        Deteksi satu frame.
        track=True  -> untuk video/webcam (ID unik, pelanggar dihitung sekali)
        track=False -> untuk gambar tunggal
        Mengembalikan: (frame_hasil, info_dict)
        """
        asli = frame.copy()
        t0 = time.time()
        if track:
            r = self.model.track(frame, persist=True, conf=self.conf, imgsz=self.imgsz,
                                 tracker="bytetrack.yaml", agnostic_nms=True, verbose=False)[0]
        else:
            r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                                   agnostic_nms=True, verbose=False)[0]
        fps = 1.0 / max(time.time() - t0, 1e-6)

        boxes = r.boxes
        if track and boxes.id is not None:
            ids = boxes.id.cpu().numpy().astype(int).tolist()
        else:
            ids = [None] * len(boxes)

        n_helm, n_tanpa = 0, 0
        for box, cls, cf, tid in zip(boxes.xyxy.cpu().numpy().astype(int),
                                     boxes.cls.cpu().numpy().astype(int),
                                     boxes.conf.cpu().numpy(), ids):
            x1, y1, x2, y2 = box.tolist()

            if tid is not None:
                # voting: kelas akhir = kelas yang paling sering muncul untuk ID ini
                h = self.riwayat.setdefault(tid, {})
                h[cls] = h.get(cls, 0) + 1
                cls = max(h, key=h.get)
                stabil = h[cls] >= self.min_frames
            else:
                stabil = True

            if cls == self.no_helm_id:
                n_tanpa += 1
                warna = MERAH
                if stabil and (tid is None or tid not in self.id_pelanggar):
                    if tid is not None:
                        self.id_pelanggar.add(tid)
                        self.id_berhelm.discard(tid)
                    self._catat_pelanggaran(asli, (x1, y1, x2, y2), tid, cls, cf, sumber)
            else:
                n_helm += 1
                warna = HIJAU
                if stabil and tid is not None and tid not in self.id_pelanggar:
                    self.id_berhelm.add(tid)

            label = f"{'ID' + str(tid) + ' ' if tid is not None else ''}{self.names[cls]} {cf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, max(y1 - th - 8, 0)), (x1 + tw + 4, max(y1, th + 8)), warna, -1)
            cv2.putText(frame, label, (x1 + 2, max(y1 - 5, th + 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # panel info di atas frame
        if track:
            teks = (f"Pelanggar: {len(self.id_pelanggar)} | Berhelm: {len(self.id_berhelm)} "
                    f"| FPS: {fps:.1f}")
        else:
            teks = f"Tanpa helm: {n_tanpa} | Berhelm: {n_helm}"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(frame, teks, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        info = {
            "helm_frame": n_helm,
            "tanpa_helm_frame": n_tanpa,
            "total_pelanggar": len(self.id_pelanggar),
            "total_berhelm": len(self.id_berhelm),
            "fps": fps,
        }
        return frame, info