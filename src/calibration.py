# -*- coding: utf-8 -*-
"""
Kalibrasyon Sistemi -- Geometrik İris Tabanlı
Seçilebilir grid: 9 nokta (3x3, hızlı) veya 25 nokta (5x5, hassas).
Her nokta sırayla gösterilir, kullanıcı bakar, iris konumu kaydedilir.
Polinom Ridge regresyon ile yüksek doğruluk: her eksen için ayrı 9/10 özellik.
"""

import os
import sys
import json
import time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CALIBRATION_FILE, CAMERA_INDEX
from gaze_estimator import GazeEstimator

# -- Zamanlama --------------------------------------------------------------
WAIT_BEFORE        = 1.2   # Nokta belirdikten sonra göz yerleşme süresi (sn)
SAMPLE_DURATION    = 1.8   # Veri toplama süresi (sn)
MIN_SAMPLES_NEEDED = 25    # Toplam minimum örnek

# -- Kenar boşlukları -------------------------------------------------------
MARGIN_X = 0.05   # Daha dar -- köşeler gerçeğe yakın
MARGIN_Y = 0.06

# -- Regresyon parametreleri ------------------------------------------------
RIDGE_ALPHA    = 3.0    # Ridge düzenlileştirme (küçük = daha esnek)
EDGE_BOOST     = 2.5    # Kenar örneklerine uygulanan ağırlık çarpanı
OUTLIER_Z      = 2.8    # MAD-tabanlı outlier z-eşiği


# ===============================================================
# Polinom özellik vektörleri (Raw - Bias column excluded)
# ===============================================================
def _feat_x_raw(gx, head_yaw):
    """Yatay eksen için 8-boyutlu polinom özellik vektörü (sabitsiz)."""
    return np.array([
        gx,
        head_yaw,
        gx * gx,
        head_yaw * head_yaw,
        gx * head_yaw,
        gx * gx * gx,
        gx * gx * head_yaw,
        gx * head_yaw * head_yaw,
    ], dtype=np.float64)


def _feat_y_raw(gy, gy_asym, gy_face, iris_z, head_pitch):
    """Dikey eksen için 9-boyutlu polinom özellik vektörü (sabitsiz)."""
    return np.array([
        gy,
        gy_face,
        gy_asym,
        head_pitch,
        iris_z,
        gy * gy,
        gy_face * gy_face,
        gy * gy_face,
        head_pitch * head_pitch,
    ], dtype=np.float64)


def _build_matrices(samples):
    Fx = np.array([_feat_x_raw(s['gx'], s['head_yaw']) for s in samples],
                  dtype=np.float64)
    Fy = np.array([_feat_y_raw(s['gy'], s.get('gy_asym', 0.0),
                               s.get('gy_face', 0.5), s.get('iris_z', 0.0),
                               s['head_pitch']) for s in samples],
                  dtype=np.float64)
    return Fx, Fy


def _normalize(X):
    mean = X.mean(axis=0)
    std  = X.std(axis=0)
    std  = np.where(std < 1e-8, 1.0, std)
    return mean, std, (X - mean) / std


def _apply_norm(X, mean, std):
    s = np.where(std < 1e-8, 1.0, std)
    return (X - mean) / s


def _weighted_ridge(X, y, w, alpha):
    """Ağırlıklı Ridge regresyon (tüm katsayılar regularize edilir)."""
    W   = np.diag(w)
    n   = X.shape[1]
    reg = alpha * np.eye(n)
    XtW = X.T @ W
    return np.linalg.pinv(XtW @ X + reg) @ (XtW @ y)


def _edge_weights(samples, sw, sh, margin=0.15, boost=EDGE_BOOST):
    """Ekranın kenar/köşe bölgesindeki örneklere daha fazla ağırlık."""
    out = []
    for s in samples:
        nx, ny = s['screen_x'] / sw, s['screen_y'] / sh
        edge = nx < margin or nx > 1 - margin or ny < margin or ny > 1 - margin
        out.append(boost if edge else 1.0)
    return np.array(out, dtype=np.float64)


def _reject_outliers(samples, z_thr=OUTLIER_Z):
    """MAD-tabanlı outlier filtresi -- her kalibrasyon noktası grubu için."""
    if not samples:
        return samples
    groups = {}
    for s in samples:
        key = (round(s['screen_x']), round(s['screen_y']))
        groups.setdefault(key, []).append(s)
    out = []
    for grp in groups.values():
        if len(grp) < 5:
            out.extend(grp); continue
        gx  = np.array([g['gx']                for g in grp])
        gy  = np.array([g['gy']                for g in grp])
        gyf = np.array([g.get('gy_face', 0.5)  for g in grp])
        cx, cy, cf = np.median(gx), np.median(gy), np.median(gyf)
        d   = np.sqrt((gx-cx)**2 + (gy-cy)**2 + (gyf-cf)**2)
        med = np.median(d)
        mad = np.median(np.abs(d - med)) + 1e-6
        z   = 0.6745 * (d - med) / mad
        out.extend(g for i, g in enumerate(grp) if abs(z[i]) <= z_thr)
    return out


class CalibrationSystem:
    """
    Seçilebilir 9 (3x3) veya 25 (5x5) noktalı kalibrasyon sistemi.
    Affine least-squares ile gaze_phi/theta -> ekran koordinatı matrisi üretir.
    """

    def __init__(self, gaze_estimator=None):
        self.estimator          = gaze_estimator
        self.calibration_data   = []
        self.calibration_matrix = None  # geriye dönük uyumluluk (v1)
        self.coeffs_x           = None  # polinom katsayıları (aktif)
        self.coeffs_y           = None
        self.norm_x             = None  # normalizasyon istatistikleri
        self.norm_y             = None
        self.screen_width       = 0
        self.screen_height      = 0
        self.last_error         = None
        self.mean_error_px      = None
        self.max_error_px       = None

    # ------------------------------------------------------------------
    # Grid nokta üretimi
    # ------------------------------------------------------------------
    def _generate_grid_points(self, screen_w, screen_h, cols, rows):
        mx = int(screen_w * MARGIN_X)
        my = int(screen_h * MARGIN_Y)

        xs = np.linspace(mx, screen_w - mx, cols, dtype=int)
        ys = np.linspace(my, screen_h - my, rows, dtype=int)

        points = []
        for row_i, y in enumerate(ys):
            row = [int(x) for x in xs]
            if row_i % 2 == 1:   # yılan düzeni
                row = list(reversed(row))
            for x in row:
                points.append((x, int(y)))
        return points

    # ------------------------------------------------------------------
    # Yardımcı: Tam ekran bilgi/bekleme ekranı göster
    # ------------------------------------------------------------------
    def _show_screen(self, window_name, screen_w, screen_h, lines,
                     wait_key=True, countdown_sec=0):
        """
        Genel amaçlı tam ekran bilgi ekranı.
        wait_key=True -> herhangi bir tuşa basılana kadar bekle.
        countdown_sec > 0 -> N saniye geri sayım sonra otomatik devam.
        Esc -> False döner (iptal).
        """
        # Tuş tamponunu temizle (Önceki pencerelerden kalan basışlar ekranı geçmesin)
        for _ in range(10):
            cv2.waitKey(1)

        t_end = time.time() + countdown_sec if countdown_sec > 0 else None

        # Arka plan gradyanını bir kez hesaplayıp kopyalıyoruz (Hızlı render için)
        bg_frame = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
        for y in range(0, screen_h, 4):
            v = int(12 + 8 * (y / screen_h))
            bg_frame[y:y+4, :] = [v, v + 2, v + 4]

        # Her döngü başladığında tuş durumunun temizlenmesi için kısa bir bekleme
        time.sleep(0.1)
        for _ in range(5):
            cv2.waitKey(1)

        while True:
            frame = bg_frame.copy()

            for text, scale, color, cy in lines:
                tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]
                cv2.putText(frame, text, (screen_w // 2 - tw // 2, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)

            if t_end is not None:
                remaining = max(0.0, t_end - time.time())
                cd_txt = f"{remaining:.1f} sn"
                cw = cv2.getTextSize(cd_txt, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)[0][0]
                cv2.putText(frame, cd_txt,
                            (screen_w // 2 - cw // 2, screen_h - 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 200, 255), 3)
                if remaining <= 0:
                    cv2.imshow(window_name, frame)
                    cv2.waitKey(30)
                    return True

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                return False
            if wait_key and key not in (0xFF, 255):
                return True
            if t_end is None and not wait_key:
                return True

    # ------------------------------------------------------------------
    # Yardımcı: Tek tur nokta döngüsü
    # ------------------------------------------------------------------
    def _run_one_round(self, cap, window_name, screen_w, screen_h,
                       grid_points, round_idx, num_rounds,
                       global_samples_saved):
        """
        Tek bir turu çalıştırır. Toplanan örneklerin listesini döner.
        aborted=True -> ([], True), aborted=False -> (samples, False)
        """
        total_pts     = len(grid_points)
        round_samples = []
        aborted       = False
        pt_done       = 0

        for pt_idx, (px, py) in enumerate(grid_points):
            phase_start = time.time()
            phase       = "wait"
            pt_samples  = []
            face_lost_t = None   # yüz kaybolunca beklemeyi dondurur

            while phase != "done":
                ret, frame = cap.read()
                if not ret:
                    cv2.waitKey(10)
                    continue

                frame       = cv2.flip(frame, 1)
                gaze_result = self.estimator.process_frame(frame)
                face_ok = gaze_result['face_detected']
                t_now   = time.time()
                elapsed = t_now - phase_start

                # Yüz kaybolunca bekleme süresini dondur
                if phase == "wait":
                    if not face_ok:
                        if face_lost_t is None:
                            face_lost_t = t_now
                        else:
                            phase_start += t_now - face_lost_t
                            face_lost_t  = t_now
                    else:
                        face_lost_t = None
                    elapsed = t_now - phase_start

                # Faz geçişleri
                if phase == "wait" and elapsed >= WAIT_BEFORE and face_ok:
                    phase       = "sample"
                    phase_start = t_now
                    elapsed     = 0.0
                    pt_samples  = []
                elif phase == "sample" and elapsed >= SAMPLE_DURATION:
                    phase = "done"

                # Örnek topla -- tüm özellikler kaydedilir
                if phase == "sample" and face_ok and gaze_result.get('features'):
                    f = gaze_result['features']
                    pt_samples.append({
                        'screen_x':   float(px),
                        'screen_y':   float(py),
                        'gx':         f['gx'],
                        'gy':         f['gy'],
                        'gy_asym':    f.get('gy_asym', 0.0),
                        'gy_face':    f.get('gy_face', 0.5),
                        'iris_z':     f.get('iris_z', 0.0),
                        'head_yaw':   f['head_yaw'],
                        'head_pitch': f['head_pitch'],
                        'round':      round_idx,   # tur bilgisi (debug)
                    })

                # -- Ekran çizimi --------------------------------------
                cal_frame = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)

                # Üst HUD şeridi
                cv2.rectangle(cal_frame, (0, 0), (screen_w, 74), (10, 10, 22), -1)

                # Tur göstergesi (sol üst) -- renkli yuvarlaklar
                for r in range(num_rounds):
                    cx_dot = 28 + r * 26
                    col_dot = (0, 200, 100) if r < round_idx else \
                              ((0, 180, 255) if r == round_idx else (60, 60, 60))
                    cv2.circle(cal_frame, (cx_dot, 20), 9, col_dot, -1)
                cv2.putText(cal_frame, f"Tur {round_idx + 1}/{num_rounds}",
                            (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 180, 255), 2)

                # Orta bilgi
                pt_per_round = total_pts
                progress_round = (pt_idx + min(1.0, elapsed /
                                  (WAIT_BEFORE + SAMPLE_DURATION))) / pt_per_round
                overall_prog   = (round_idx + progress_round) / num_rounds
                info = (f"Nokta {pt_idx + 1}/{total_pts}  |  "
                        f"Toplam ornek: {global_samples_saved + len(round_samples)}")
                tw = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0][0]
                cv2.putText(cal_frame, info, (screen_w // 2 - tw // 2, 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)

                # Yüz durumu (sağ)
                face_txt = "Yuz: OK" if face_ok else "! YUZ YOK !"
                face_col = (0, 220, 100) if face_ok else (0, 60, 255)
                cv2.putText(cal_frame, face_txt, (screen_w - 230, 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, face_col, 2)

                # Toplam ilerleme çubuğu (alt)
                bx, by = 50, screen_h - 36
                bw, bh = screen_w - 100, 14
                cv2.rectangle(cal_frame, (bx, by), (bx + bw, by + bh), (30, 30, 40), -1)
                fw = int(bw * overall_prog)
                # renk: mavi->yeşil
                bar_g = int(80 + 170 * overall_prog)
                bar_b = int(220 - 200 * overall_prog)
                cv2.rectangle(cal_frame, (bx, by), (bx + fw, by + bh),
                              (bar_b, bar_g, 0), -1)
                pct_txt = f"Genel ilerleme: %{int(overall_prog * 100)}"
                ptw = cv2.getTextSize(pct_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
                cv2.putText(cal_frame, pct_txt,
                            (screen_w // 2 - ptw // 2, screen_h - 48),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1)

                # Tamamlanan noktalar
                for prev_x, prev_y in grid_points[:pt_idx]:
                    cv2.circle(cal_frame, (prev_x, prev_y), 6, (0, 120, 0), -1)
                    cv2.circle(cal_frame, (prev_x, prev_y), 8, (0, 80, 0), 1)
                # İlerideki noktalar
                for fut_x, fut_y in grid_points[pt_idx + 1:]:
                    cv2.circle(cal_frame, (fut_x, fut_y), 4, (50, 50, 60), -1)

                # Aktif nokta animasyonu
                bar_w = 70
                if phase == "wait":
                    pulse = int(10 * abs(np.sin(t_now * 4)))
                    cv2.circle(cal_frame, (px, py), 30 + pulse, (100, 60, 0), 2)
                    cv2.circle(cal_frame, (px, py), 19, (200, 130, 0), 3)
                    cv2.circle(cal_frame, (px, py), 12, (255, 185, 0), -1)
                    cv2.circle(cal_frame, (px, py),  4, (255, 255, 255), -1)
                    fill = int(bar_w * min(1.0, elapsed / max(WAIT_BEFORE, 1e-6)))
                    cv2.rectangle(cal_frame, (px - bar_w//2, py + 26),
                                  (px + bar_w//2, py + 36), (40, 40, 40), -1)
                    cv2.rectangle(cal_frame, (px - bar_w//2, py + 26),
                                  (px - bar_w//2 + fill, py + 36), (200, 130, 0), -1)
                    hint = "Odaklan, bekle..." if face_ok else "! Yuzu kameraya don !"
                    hcol = (0, 180, 255) if face_ok else (0, 60, 255)
                else:
                    pulse = int(8 * abs(np.sin(t_now * 10)))
                    cv2.circle(cal_frame, (px, py), 26 + pulse, (0, 80, 0), 2)
                    cv2.circle(cal_frame, (px, py), 18, (0, 180, 0), 3)
                    cv2.circle(cal_frame, (px, py), 12, (0, 250, 65), -1)
                    cv2.circle(cal_frame, (px, py),  4, (255, 255, 255), -1)
                    fill = int(bar_w * min(1.0, elapsed / max(SAMPLE_DURATION, 1e-6)))
                    cv2.rectangle(cal_frame, (px - bar_w//2, py + 26),
                                  (px + bar_w//2, py + 36), (40, 40, 40), -1)
                    cv2.rectangle(cal_frame, (px - bar_w//2, py + 26),
                                  (px - bar_w//2 + fill, py + 36), (0, 210, 70), -1)
                    hint = f"Ornekleniyor... ({len(pt_samples)} ornek)"
                    hcol = (0, 255, 100)

                hw = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
                cv2.putText(cal_frame, hint,
                            (screen_w // 2 - hw // 2, screen_h - 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, hcol, 2)

                cv2.imshow(window_name, cal_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    aborted = True
                    phase   = "done"
                elif key in (ord('q'), ord('Q')):
                    aborted = False
                    phase   = "done"
                    pt_idx  = total_pts
                    break

            if aborted:
                break

            if pt_samples:
                round_samples.extend(pt_samples)
                pt_done += 1

            if pt_idx >= total_pts:
                break

        return round_samples, aborted

    # ------------------------------------------------------------------
    # Ana kalibrasyon döngüsü (çok turlu)
    # ------------------------------------------------------------------
    def run_calibration(self, cap=None, num_points=25, num_rounds=1):
        """
        num_points : 9 (3x3 grid) veya 25 (5x5 grid)
        num_rounds : kaç tur kalibrasyon yapılacak (varsayılan 1)
        """
        self.num_rounds = num_rounds
        if self.estimator is None:
            print("HATA: GazeEstimator tanımlanmamış!")
            return False

        if num_points == 9:
            cols, rows = 3, 3
        else:
            cols, rows = 5, 5
            num_points = 25

        own_cap = False
        if cap is None:
            cap = cv2.VideoCapture(CAMERA_INDEX)
            own_cap = True

        if not cap.isOpened():
            print("HATA: Webcam açılamadı!")
            return False

        # Ekran boyutları
        try:
            from screeninfo import get_monitors
            monitor = get_monitors()[0]
            screen_w, screen_h = monitor.width, monitor.height
        except Exception:
            screen_w, screen_h = 1920, 1080

        self.screen_width  = screen_w
        self.screen_height = screen_h
        self.estimator.set_screen_size(screen_w, screen_h)

        grid_points = self._generate_grid_points(screen_w, screen_h, cols, rows)
        total_pts   = len(grid_points)
        est_sec     = int((WAIT_BEFORE + SAMPLE_DURATION) * total_pts * num_rounds)

        print(f"\n{'='*60}")
        print(f"  {num_rounds} TUR KALIBRASYON -- {total_pts} nokta x {num_rounds} tur")
        print(f"  Tahmini süre: ~{est_sec}sn")
        print(f"  Esc = iptal  |  Q = mevcut turu bitir")
        print(f"{'='*60}")

        if hasattr(self.estimator, 'reset_smoothing'):
            self.estimator.reset_smoothing()

        # Tuş tamponunu temizle
        for _ in range(15):
            cv2.waitKey(1)

        window_name = "Kalibrasyon"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)
        cv2.waitKey(10)

        # -- Giriş ekranı --------------------------------------------
        intro_lines = [
            ("COKLU TUR KALIBRASYONU",
             1.8, (0, 220, 100), screen_h // 2 - 200),
            (f"{num_rounds} tur x {total_pts} nokta = {num_rounds * total_pts} olcum",
             0.9, (0, 180, 255), screen_h // 2 - 120),
            ("Her turda kafanizi HAFIFCE farkli pozisyona alin.",
             0.8, (210, 210, 210), screen_h // 2 - 50),
            ("(biraz asagi, yukari veya sola/saga egme -- buyuk hareket degil)",
             0.65, (160, 160, 200), screen_h // 2 + 5),
            ("Bu sayede farkli kafa acilari egitim verisine katilir.", 
             0.65, (160, 160, 160), screen_h // 2 + 55),
            ("Sari nokta = bekle/odaklan   |   Yesil = ornekleniyor",
             0.7, (200, 200, 100), screen_h // 2 + 115),
            (f"Tahmini toplam sure: ~{est_sec} saniye",
             0.65, (130, 130, 130), screen_h // 2 + 165),
            ("Esc = iptal",
             0.55, (100, 100, 100), screen_h // 2 + 215),
            ("Hazirsan HERHANGI BIR TUSA bas.",
             0.95, (0, 220, 255), screen_h - 80),
        ]
        if not self._show_screen(window_name, screen_w, screen_h,
                                  intro_lines, wait_key=True):
            cv2.destroyWindow(window_name)
            if own_cap:
                cap.release()
            return False

        # -- Çok turlu döngü -----------------------------------------
        self.calibration_data = []
        global_samples        = 0
        all_aborted           = False

        for round_idx in range(num_rounds):
            print(f"\n  -- Tur {round_idx + 1}/{num_rounds} başlıyor ----------")

            # Tur arası ekranı (ilk tur hariç)
            if round_idx > 0:
                between_lines = [
                    (f"TUR {round_idx} TAMAMLANDI!",
                     1.6, (0, 220, 100), screen_h // 2 - 200),
                    (f"Toplam ornekler: {global_samples}",
                     0.85, (0, 180, 255), screen_h // 2 - 120),
                    ("Simdi kafanizi HAFIFCE farkli bir pozisyona alin:",
                     0.85, (210, 210, 210), screen_h // 2 - 50),
                ]
                if round_idx == 1:
                    between_lines += [
                        ("  Tur 1: Normal pozisyon  OK",
                         0.7, (100, 200, 100), screen_h // 2 + 20),
                        ("  Tur 2 icin: Hafifce one egil veya asagi bak",
                         0.75, (0, 200, 255), screen_h // 2 + 80),
                    ]
                elif round_idx == 2:
                    between_lines += [
                        ("  Tur 1 & 2: Tamamlandi  OK",
                         0.7, (100, 200, 100), screen_h // 2 + 20),
                        ("  Tur 3 icin: Biraz yukari bak veya hafif geriye yaslan",
                         0.75, (0, 200, 255), screen_h // 2 + 80),
                    ]
                between_lines += [
                    (f"Sonraki: Tur {round_idx + 1}/{num_rounds}  -- {total_pts} nokta",
                     0.8, (200, 200, 100), screen_h // 2 + 180),
                    ("Hazirsan HERHANGI BIR TUSA bas.  (Esc = iptal)",
                     0.9, (0, 220, 255), screen_h - 80),
                ]
                if not self._show_screen(window_name, screen_w, screen_h,
                                          between_lines, wait_key=True):
                    all_aborted = True
                    break

            # Webcam tamponunu temizle
            for _ in range(10):
                cap.read()

            # Tek turu çalıştır
            round_samples, aborted = self._run_one_round(
                cap, window_name, screen_w, screen_h,
                grid_points, round_idx, num_rounds, global_samples,
            )

            if aborted:
                all_aborted = True
                print(f"  Tur {round_idx + 1} iptal edildi.")
                break

            self.calibration_data.extend(round_samples)
            global_samples += len(round_samples)
            print(f"  Tur {round_idx + 1} tamamlandı: {len(round_samples)} örnek "
                  f"[Toplam: {global_samples}]")

        cv2.destroyWindow(window_name)

        if all_aborted:
            print("  Kalibrasyon iptal edildi.")
            if own_cap:
                cap.release()
            return False

        print(f"\n  {'='*50}")
        print(f"  Tüm turlar tamamlandı: {global_samples} toplam örnek")
        print(f"  ({num_rounds} tur x ~{global_samples // max(num_rounds, 1)} örnek/tur)")

        if global_samples < MIN_SAMPLES_NEEDED:
            print(f"HATA: Yetersiz örnek ({global_samples} < {MIN_SAMPLES_NEEDED})")
            if own_cap:
                cap.release()
            return False

        success = self._compute_calibration_matrix()

        if success:
            print("  Kalibrasyon tamamlandı -- kaydediliyor...")
            self.save_calibration()

        if own_cap:
            cap.release()

        return success

    # ------------------------------------------------------------------
    # Polinom Ridge regresyon ile kalibrasyon katsayıları
    # ------------------------------------------------------------------
    def _compute_calibration_matrix(self):
        n = len(self.calibration_data)
        if n < MIN_SAMPLES_NEEDED:
            self.last_error = f"Yetersiz örnek ({n} < {MIN_SAMPLES_NEEDED})"
            print(f"HATA: {self.last_error}")
            return False

        # Eksik özellikli eski örnekleri filtrele
        valid = [d for d in self.calibration_data if 'gx' in d]
        if len(valid) < MIN_SAMPLES_NEEDED:
            self.last_error = (f"Özellik eksik -- eski kalibrasyon verisi? "
                               f"Geçerli: {len(valid)}/{n}")
            print(f"HATA: {self.last_error}")
            return False

        # Outlier filtresi
        before  = len(valid)
        valid   = _reject_outliers(valid)
        removed = before - len(valid)
        if removed:
            print(f"  Outlier filtresi: {removed} örnek çıkarıldı -> {len(valid)} kaldı")

        # Çok turlu (Polinom) kalibrasyon hesaplama
        try:
            Fx, Fy = _build_matrices(valid)
            dst_x  = np.array([d['screen_x'] for d in valid], dtype=np.float64)
            dst_y  = np.array([d['screen_y'] for d in valid], dtype=np.float64)

            mean_dst_x = float(np.mean(dst_x))
            mean_dst_y = float(np.mean(dst_y))

            # Kenar ağırlıkları
            w = _edge_weights(valid, self.screen_width, self.screen_height)

            # Normalizasyon
            mean_x, std_x, Fx_n = _normalize(Fx)
            mean_y, std_y, Fy_n = _normalize(Fy)

            # Ağırlıklı Ridge regresyon (hedef koordinatlar merkezlenir)
            self.coeffs_x = _weighted_ridge(Fx_n, dst_x - mean_dst_x, w, RIDGE_ALPHA)
            self.coeffs_y = _weighted_ridge(Fy_n, dst_y - mean_dst_y, w, RIDGE_ALPHA)
            self.norm_x   = {'mean': mean_x.tolist(), 'std': std_x.tolist(), 'target_mean': mean_dst_x}
            self.norm_y   = {'mean': mean_y.tolist(), 'std': std_y.tolist(), 'target_mean': mean_dst_y}
            self.calibration_matrix = None

            # Eğitim hatası (öngörülere merkez ortalaması eklenir)
            pred_x  = Fx_n @ self.coeffs_x + mean_dst_x
            pred_y  = Fy_n @ self.coeffs_y + mean_dst_y
            errors  = np.sqrt((pred_x - dst_x)**2 + (pred_y - dst_y)**2)
            self.mean_error_px = float(np.mean(errors))
            self.max_error_px  = float(np.max(errors))
            p90 = float(np.percentile(errors, 90))

            print(f"  -- Kalibrasyon Sonuçları -----------------")
            print(f"  Ort. hata : {self.mean_error_px:.1f} px")
            print(f"  P90 hata  : {p90:.1f} px")
            print(f"  Maks hata : {self.max_error_px:.1f} px")
            if self.mean_error_px < 40:
                print(f"  Kalibrasyon MÜKEMMEL!")
            elif self.mean_error_px < 80:
                print(f"  Kalibrasyon İYİ.")
            else:
                print(f"  UYARI: Yüksek hata -- yeniden kalibrasyon önerilir.")
            print(f"  ------------------------------------------")

            self.last_error = None
            return True

        except Exception as e:
            import traceback; traceback.print_exc()
            self.last_error = str(e)
            print(f"Kalibrasyon hesaplama hatası: {e}")
            return False

    # ------------------------------------------------------------------
    # Kaydet / Yükle
    # ------------------------------------------------------------------
    def save_calibration(self, filepath=None):
        filepath = filepath or CALIBRATION_FILE
        data = {
            'version':            5,
            'screen_width':       self.screen_width,
            'screen_height':      self.screen_height,
            'coeffs_x':           self.coeffs_x.tolist() if self.coeffs_x is not None else None,
            'coeffs_y':           self.coeffs_y.tolist() if self.coeffs_y is not None else None,
            'norm_x':             self.norm_x,
            'norm_y':             self.norm_y,
            'mean_error_px':      self.mean_error_px,
            'calibration_data':   self.calibration_data,
            'calibration_matrix': self.calibration_matrix.tolist() if self.calibration_matrix is not None else None,
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Kalibrasyon kaydedildi: {filepath}")

    def load_calibration(self, filepath=None):
        filepath = filepath or CALIBRATION_FILE
        if not os.path.exists(filepath):
            print(f"Kalibrasyon dosyası bulunamadı: {filepath}")
            return False
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.screen_width     = data['screen_width']
            self.screen_height    = data['screen_height']
            self.calibration_data = data.get('calibration_data', [])
            self.mean_error_px    = data.get('mean_error_px')

            if data.get('coeffs_x') and data.get('coeffs_y'):
                cx = data['coeffs_x']
                cy = data['coeffs_y']
                nx = data.get('norm_x')
                ny = data.get('norm_y')
                # Boyut uyumu kontrolü
                if (len(cx) == GazeEstimator.FEATURE_DIM_X and
                        len(cy) == GazeEstimator.FEATURE_DIM_Y and nx and ny):
                    self.coeffs_x = np.array(cx, dtype=np.float64)
                    self.coeffs_y = np.array(cy, dtype=np.float64)
                    self.norm_x   = nx
                    self.norm_y   = ny
                    ver = data.get('version', '?')
                    print(f"  Kalibrasyon yüklendi (v{ver}): "
                          f"{self.screen_width}x{self.screen_height}")
                    if self.mean_error_px:
                        print(f"  Kayıtlı ort. hata: {self.mean_error_px:.1f} px")
                    return True
                else:
                    print("  Uyumsuz kalibrasyon boyutu -- yeniden kalibrasyon gerekli.")
                    return False

            # Geriye dönük uyumluluk: eski affine matris
            if data.get('calibration_matrix'):
                self.calibration_matrix = np.array(data['calibration_matrix'])
                print("  Eski kalibrasyon (affine) yüklendi -- yeniden kalibrasyon önerilir.")
                return True

            print("  Kalibrasyon verisi bulunamadı, yeniden kalibrasyon gerekli.")
            return False
        except Exception as e:
            print(f"  Kalibrasyon yükleme hatası: {e}")
            return False

    def apply_to_estimator(self, estimator):
        """Yüklü kalibrasyon katsayılarını estimator'a uygular."""
        if self.coeffs_x is not None and self.coeffs_y is not None:
            estimator.set_calibration(
                self.coeffs_x.tolist(), self.coeffs_y.tolist(),
                norm_x=self.norm_x, norm_y=self.norm_y,
            )
            return True
        elif self.calibration_matrix is not None:
            estimator.set_calibration(self.calibration_matrix.tolist())
            return True
        return False

    # Geriye dönük uyumluluk
    def generate_calibration_points(self, screen_w, screen_h, n_points=None):
        return []


# -- Bağımsız test ---------------------------------------------------------
if __name__ == "__main__":
    estimator  = GazeEstimator()
    cal_system = CalibrationSystem(gaze_estimator=estimator)

    success = cal_system.run_calibration(num_points=25)
    print("Başarılı!" if success else "Başarısız veya iptal.")
    estimator.release()
