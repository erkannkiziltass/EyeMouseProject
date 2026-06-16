# -*- coding: utf-8 -*-
"""
Gaze Tahmin Modülü -- MediaPipe Iris Geometrisi Tabanlı (Önerilen Yöntem)
CNN modeli YOK. Doğrudan iris landmark pozisyonundan bakış yönü hesaplanır.
"""

import os
import sys
import numpy as np
import cv2
import mediapipe as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    SMOOTHING_FACTOR,
    LEFT_EYE_REGION, RIGHT_EYE_REGION,
    MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE
)

# -- MediaPipe İris Landmark İndeksleri (refine_landmarks=True gerekli) --------
# Sol göz
LEFT_IRIS_CENTER  = 473   # iris merkezi
LEFT_EYE_INNER   = 362   # iç köşe
LEFT_EYE_OUTER   = 263   # dış köşe
LEFT_EYE_TOP     = 386   # üst kenar
LEFT_EYE_BOTTOM  = 374   # alt kenar

# Sağ göz
RIGHT_IRIS_CENTER = 468  # iris merkezi
RIGHT_EYE_INNER  = 133   # iç köşe
RIGHT_EYE_OUTER  = 33    # dış köşe
RIGHT_EYE_TOP    = 159   # üst kenar
RIGHT_EYE_BOTTOM = 145   # alt kenar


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


class GazeEstimator:
    FEATURE_DIM_X = 8
    FEATURE_DIM_Y = 9

    """
    MediaPipe Face Mesh iris geometrisi ile gerçek zamanlı gaze tahmin sistemi.
    Eğitilmiş model gerekmez; iris merkezi ve göz köşeleri kullanılarak
    phi (yatay) ve theta (dikey) açıları geometrik olarak hesaplanır.
    """

    def __init__(self, model_path=None, use_improved=False):
        # model_path/use_improved parametreleri geriye dönük uyumluluk için tutuldu

        # MediaPipe Face Mesh -- iris için refine_landmarks=True şart
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )

        # Smoothing (median + EMA)
        self.gaze_history_x = []
        self.gaze_history_y = []
        self.history_size   = 9

        self.smooth_x = None
        self.smooth_y = None
        self.smoothing_factor = SMOOTHING_FACTOR

        # Kalibrasyon ve ekran
        self.calibration_matrix = None
        self.coeffs_x           = None
        self.coeffs_y           = None
        self.norm_x             = None
        self.norm_y             = None
        self.screen_width       = 1920
        self.screen_height      = 1080

        print("GazeEstimator (iris geometri) yüklendi -- model gerekmez.")

    # ------------------------------------------------------------------
    # İris tabanlı geometrik gaze hesaplaması
    # ------------------------------------------------------------------
    def _get_geometric_gaze(self, landmarks, frame_w, frame_h):
        """
        Sol ve sağ gözden iris offset'ini hesaplar;
        birleşik phi/theta döndürür.
        Returns:
            (phi, theta) -- normalleştirilmiş birim, yaklaşık [-0.5, 0.5] aralığında
            None -- yüz veya iris tespiti başarısız ise
        """
        try:
            lm = landmarks

            def pt(idx):
                return np.array([lm[idx].x * frame_w,
                                 lm[idx].y * frame_h], dtype=np.float64)

            # -- Sol göz ----------------------------------------------
            l_iris   = pt(LEFT_IRIS_CENTER)
            l_inner  = pt(LEFT_EYE_INNER)
            l_outer  = pt(LEFT_EYE_OUTER)
            l_top    = pt(LEFT_EYE_TOP)
            l_bottom = pt(LEFT_EYE_BOTTOM)

            l_center = (l_inner + l_outer) * 0.5
            l_width  = np.linalg.norm(l_outer - l_inner)
            l_height = np.linalg.norm(l_bottom - l_top)

            if l_width < 1e-5 or l_height < 1e-5:
                return None

            l_offset_x = (l_iris[0] - l_center[0]) / l_width   # [-0.5, 0.5]
            l_offset_y = (l_iris[1] - l_center[1]) / l_height  # [-0.5, 0.5]

            # -- Sağ göz ----------------------------------------------
            r_iris   = pt(RIGHT_IRIS_CENTER)
            r_inner  = pt(RIGHT_EYE_INNER)
            r_outer  = pt(RIGHT_EYE_OUTER)
            r_top    = pt(RIGHT_EYE_TOP)
            r_bottom = pt(RIGHT_EYE_BOTTOM)

            r_center = (r_inner + r_outer) * 0.5
            r_width  = np.linalg.norm(r_outer - r_inner)
            r_height = np.linalg.norm(r_bottom - r_top)

            if r_width < 1e-5 or r_height < 1e-5:
                return None

            r_offset_x = (r_iris[0] - r_center[0]) / r_width
            r_offset_y = (r_iris[1] - r_center[1]) / r_height

            # -- İki gözün ortalaması ----------------------------------
            phi   =  (l_offset_x + r_offset_x) * 0.5   # yatay (+ sağ)
            theta = -(l_offset_y + r_offset_y) * 0.5   # dikey (+ yukarı, ters eksen)

            return phi, theta

        except Exception:
            return None

    # ------------------------------------------------------------------
    # Ekran koordinatlarına dönüşüm
    # ------------------------------------------------------------------
    def gaze_to_screen(self, theta, phi, features=None):
        if self.coeffs_x is not None and self.coeffs_y is not None and features is not None:
            # Yeni polinom modu
            fx = _feat_x_raw(features['gx'], features['head_yaw'])
            fy = _feat_y_raw(features['gy'], features.get('gy_asym', 0.0),
                             features.get('gy_face', 0.5), features.get('iris_z', 0.0),
                             features['head_pitch'])

            # Normalize et
            mean_x = np.array(self.norm_x['mean'], dtype=np.float64)
            std_x  = np.array(self.norm_x['std'], dtype=np.float64)
            mean_y = np.array(self.norm_y['mean'], dtype=np.float64)
            std_y  = np.array(self.norm_y['std'], dtype=np.float64)

            fx_n = (fx - mean_x) / np.where(std_x < 1e-8, 1.0, std_x)
            fy_n = (fy - mean_y) / np.where(std_y < 1e-8, 1.0, std_y)

            target_mean_x = self.norm_x.get('target_mean', self.screen_width / 2)
            target_mean_y = self.norm_y.get('target_mean', self.screen_height / 2)

            screen_x = float(fx_n @ self.coeffs_x + target_mean_x)
            screen_y = float(fy_n @ self.coeffs_y + target_mean_y)
        elif self.calibration_matrix is not None:
            # Eski affine modu
            vec = np.array([phi, theta, 1.0])
            sp  = self.calibration_matrix @ vec
            screen_x = sp[0]
            screen_y = sp[1]
        else:
            # Ham geometri -> basit doğrusal haritalama
            screen_x = self.screen_width  / 2 + phi   * self.screen_width  * 1.8
            screen_y = self.screen_height / 2 - theta * self.screen_height * 2.2

        screen_x = max(0, min(self.screen_width  - 1, screen_x))
        screen_y = max(0, min(self.screen_height - 1, screen_y))
        return screen_x, screen_y

    # ------------------------------------------------------------------
    # Smoothing
    # ------------------------------------------------------------------
    def reset_smoothing(self):
        self.smooth_x = None
        self.smooth_y = None
        self.gaze_history_x = []
        self.gaze_history_y = []

    def smooth_position(self, x, y):
        self.gaze_history_x.append(x)
        self.gaze_history_y.append(y)
        if len(self.gaze_history_x) > self.history_size:
            self.gaze_history_x.pop(0)
            self.gaze_history_y.pop(0)

        median_x = float(np.median(self.gaze_history_x))
        median_y = float(np.median(self.gaze_history_y))

        if self.smooth_x is None:
            self.smooth_x = median_x
            self.smooth_y = median_y
        else:
            α = self.smoothing_factor
            self.smooth_x = α * median_x + (1 - α) * self.smooth_x
            self.smooth_y = α * median_y + (1 - α) * self.smooth_y

        return self.smooth_x, self.smooth_y

    # ------------------------------------------------------------------
    # Konfigürasyon
    # ------------------------------------------------------------------
    def set_screen_size(self, width, height):
        self.screen_width  = width
        self.screen_height = height

    def set_calibration(self, cx_or_matrix, cy=None, norm_x=None, norm_y=None):
        """
        Kalibrasyon verilerini ayarlar.
        İki mod desteklenir:
        1. Eski mod: set_calibration(affine_matrix)
        2. Yeni mod: set_calibration(coeffs_x, coeffs_y, norm_x, norm_y)
        """
        if cy is None:
            # Eski mod: affine matrisi
            self.calibration_matrix = np.array(cx_or_matrix)
            self.coeffs_x = None
            self.coeffs_y = None
            self.norm_x = None
            self.norm_y = None
        else:
            # Yeni mod: polinom katsayıları
            self.calibration_matrix = None
            self.coeffs_x = np.array(cx_or_matrix, dtype=np.float64)
            self.coeffs_y = np.array(cy, dtype=np.float64)
            self.norm_x = norm_x
            self.norm_y = norm_y

    # ------------------------------------------------------------------
    # Ana çerçeve işleme
    # ------------------------------------------------------------------
    def process_frame(self, frame):
        """
        BGR frame alır; gaze sonuçlarını dict olarak döndürür.
        """
        result = {
            'screen_x':     self.screen_width  / 2,
            'screen_y':     self.screen_height / 2,
            'theta':        0.0,
            'phi':          0.0,
            'face_detected': False,
            'left_eye_patch':  None,
            'right_eye_patch': None,
            'landmarks':    None,
        }

        frame_h, frame_w = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mesh_res  = self.face_mesh.process(frame_rgb)

        if not mesh_res.multi_face_landmarks:
            return result

        face_lm = mesh_res.multi_face_landmarks[0]
        result['face_detected'] = True
        result['landmarks']     = face_lm

        gaze = self._get_geometric_gaze(face_lm.landmark, frame_w, frame_h)
        if gaze is None:
            return result

        phi, theta = gaze
        result['phi']   = phi
        result['theta'] = theta

        # -- Kalibrasyon Özellikleri (Polynomial Features) --
        nl = face_lm.landmark

        def pt(idx):
            return np.array([nl[idx].x * frame_w,
                             nl[idx].y * frame_h], dtype=np.float64)

        l_iris   = pt(LEFT_IRIS_CENTER)
        l_inner  = pt(LEFT_EYE_INNER)
        l_outer  = pt(LEFT_EYE_OUTER)
        l_top    = pt(LEFT_EYE_TOP)
        l_bottom = pt(LEFT_EYE_BOTTOM)
        l_center = (l_inner + l_outer) * 0.5
        l_height = max(1e-5, np.linalg.norm(l_bottom - l_top))
        l_offset_y = (l_iris[1] - l_center[1]) / l_height

        r_iris   = pt(RIGHT_IRIS_CENTER)
        r_inner  = pt(RIGHT_EYE_INNER)
        r_outer  = pt(RIGHT_EYE_OUTER)
        r_top    = pt(RIGHT_EYE_TOP)
        r_bottom = pt(RIGHT_EYE_BOTTOM)
        r_center = (r_inner + r_outer) * 0.5
        r_height = max(1e-5, np.linalg.norm(r_bottom - r_top))
        r_offset_y = (r_iris[1] - r_center[1]) / r_height

        gy_asym = float(l_offset_y - r_offset_y)

        width = max(1e-5, abs(nl[454].x - nl[234].x))
        head_yaw = float((nl[1].x - nl[234].x) / width - 0.5)

        height = max(1e-5, abs(nl[152].y - nl[10].y))
        head_pitch = float((nl[1].y - nl[10].y) / height - 0.5)

        gy_face = float((nl[10].y + nl[152].y) * 0.5)
        iris_z = float(-(nl[468].z + nl[473].z) * 0.5)

        result['features'] = {
            'gx':         phi,
            'gy':         theta,
            'gy_asym':    gy_asym,
            'gy_face':    gy_face,
            'iris_z':     iris_z,
            'head_yaw':   head_yaw,
            'head_pitch': head_pitch
        }

        screen_x, screen_y = self.gaze_to_screen(theta, phi, result['features'])
        result['raw_screen_x'] = screen_x
        result['raw_screen_y'] = screen_y

        sx, sy = self.smooth_position(screen_x, screen_y)
        result['screen_x'] = sx
        result['screen_y'] = sy

        return result

    # ------------------------------------------------------------------
    # Debug çizimi
    # ------------------------------------------------------------------
    def draw_debug_info(self, frame, result):
        h, w = frame.shape[:2]

        if result['face_detected']:
            cv2.putText(frame, "Yuz: TESPIT EDILDI", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Yuz: BULUNAMADI", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            return frame

        cv2.putText(frame, f"Phi:   {result['phi']:.4f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(frame, f"Theta: {result['theta']:.4f}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(frame, f"X: {result['screen_x']:.0f}", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, f"Y: {result['screen_y']:.0f}", (10, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Gaze yönü oku
        cx, cy = w // 2, h // 2
        ax = int(cx + result['phi']   * w * 0.8)
        ay = int(cy - result['theta'] * h * 1.2)
        cv2.arrowedLine(frame, (cx, cy), (ax, ay), (0, 255, 0), 2, tipLength=0.3)

        return frame

    # ------------------------------------------------------------------
    # Geriye dönük uyumluluk (eski kod extract_eye_patch/predict_gaze çağırabilir)
    # ------------------------------------------------------------------
    def extract_eye_patch(self, *args, **kwargs):
        return None

    def predict_gaze(self, *args, **kwargs):
        return None

    def release(self):
        self.face_mesh.close()


if __name__ == "__main__":
    print("GazeEstimator (iris geometri) testi")
    estimator = GazeEstimator()
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        result = estimator.process_frame(frame)
        frame  = estimator.draw_debug_info(frame, result)
        cv2.imshow("Gaze Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    estimator.release()
