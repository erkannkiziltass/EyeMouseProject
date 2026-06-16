# -*- coding: utf-8 -*-
"""
Göz ile Fare Kontrol Sistemi - Merkezi Konfigürasyon Dosyası
Tüm ayarlar burada tanımlanır.
"""

import os

# ============================================================
# Proje Yolları
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = os.path.join(PROJECT_ROOT, "MPIIGaze", "MPIIGaze")
NORMALIZED_DATA_DIR = os.path.join(DATASET_ROOT, "Data", "Normalized")
ORIGINAL_DATA_DIR = os.path.join(DATASET_ROOT, "Data", "Original")
MODEL_SAVE_DIR = os.path.join(PROJECT_ROOT, "models")
CALIBRATION_FILE = os.path.join(PROJECT_ROOT, "calibration_data.json")

# Model dosyaları oluşturulacak dizin
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# ============================================================
# Dataset Ayarları
# ============================================================
NUM_PARTICIPANTS = 15  # p00 - p14
PARTICIPANT_IDS = [f"p{i:02d}" for i in range(NUM_PARTICIPANTS)]

# ============================================================
# Model Ayarları
# ============================================================
# Göz patch boyutları (MPIIGaze normalized format)
EYE_PATCH_WIDTH = 60
EYE_PATCH_HEIGHT = 36

# Eğitim hiperparametreleri
BATCH_SIZE = 128
LEARNING_RATE = 0.001
NUM_EPOCHS = 15
WEIGHT_DECAY = 1e-4
TRAIN_SPLIT = 0.8  # %80 eğitim, %20 doğrulama

# Model kayıt yolu
BEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "gazenet_best.pth")

# ============================================================
# Webcam Ayarları
# ============================================================
CAMERA_INDEX = 0  # Varsayılan webcam
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# ============================================================
# Göz Kırpma Tespiti Ayarları
# ============================================================
# EAR (Eye Aspect Ratio) eşik değerleri
EAR_THRESHOLD = 0.21  # Bu değerin altında göz kapalı sayılır
EAR_CONSEC_FRAMES = 2  # Minimum ardışık frame (göz kırpma tespiti için)

# Göz kırpma zamanlama (saniye) — tek göz kırpma (wink)
WINK_MIN_DURATION = 0.05   # Minimum kırpma süresi
WINK_MAX_DURATION = 0.55   # Maximum kırpma süresi
WINK_COOLDOWN = 0.45       # İki tıklama arası bekleme
EAR_CALIBRATION_FRAMES = 45  # EAR eşiği kalibrasyonu için frame sayısı
EAR_WINK_RATIO = 0.62      # Kapalı göz EAR / açık göz EAR oranı eşiği

# ============================================================
# Fare Kontrol Ayarları
# ============================================================
# Smoothing parametreleri
SMOOTHING_FACTOR = 0.08  # EMA smoothing (0-1, düşük = daha yumuşak) - düşük = stabil
SMOOTHING_WINDOW = 9     # Hareketli ortalama pencere boyutu (arttırıldı)

# Fare hassasiyet çarpanı
MOUSE_SENSITIVITY_X = 1.0
# MOUSE_SENSITIVITY_Y config sonunda tanimli

# Minimum hareket eşiği (piksel) - titreşimi önler
MIN_MOVEMENT_THRESHOLD = 5

# Fare hızı limiti (piksel/frame)
MAX_MOUSE_SPEED = 30

# ============================================================
# Kalibrasyon Ayarları
# ============================================================
CALIBRATION_GRID_COLS = 4       # 4×4 = 16 nokta (hız + doğruluk dengesi)
CALIBRATION_GRID_ROWS = 4
CALIBRATION_MARGIN_X = 0.06     # Kenar boşluğu (ekran oranı)
CALIBRATION_MARGIN_Y = 0.08
CALIBRATION_SETTLE_TIME = 0.8   # Nokta belirdikten sonra bekleme (sn)
CALIBRATION_SAMPLE_TIME = 1.2   # Örnek toplama süresi (sn)
CALIBRATION_MIN_SAMPLES_PER_POINT = 20
CALIBRATION_MIN_TOTAL_SAMPLES = 120
CALIBRATION_RIDGE_ALPHA = 8.0   # Ridge regresyon düzenlileştirme
CALIBRATION_VALIDATION_POINTS = 4
CALIBRATION_MAX_ACCEPTABLE_ERROR = 90  # px — doğrulama eşiği

# ============================================================
# GUI Ayarları
# ============================================================
GUI_WINDOW_TITLE = "Göz ile Fare Kontrolü"
GUI_WIDTH = 400
GUI_HEIGHT = 500

# ============================================================
# MediaPipe Ayarları
# ============================================================
# Face Mesh landmark indeksleri
# Sol göz
LEFT_EYE_LANDMARKS = [362, 385, 387, 263, 373, 380]
# Sağ göz
RIGHT_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]

# Göz çevresi (kırpma için genişletilmiş bölge)
LEFT_EYE_REGION = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_REGION = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# MediaPipe güven eşikleri
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.5

# Iris tabanlı gaze landmark'ları (refine_landmarks=True gerekir)
LEFT_EYE_INNER = 362
LEFT_EYE_OUTER = 263
LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374
LEFT_IRIS = 468

RIGHT_EYE_INNER = 133
RIGHT_EYE_OUTER = 33
RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145
RIGHT_IRIS = 473

# Kafa pozisyonu telafisi
FACE_LEFT = 234
FACE_RIGHT = 454
NOSE_TIP = 1
FOREHEAD = 10
CHIN = 152
HEAD_YAW_COMPENSATION = 0.35
# Dikey eksen hassasiyeti (kalibrasyon sonrasi ek carpan)
MOUSE_SENSITIVITY_Y = 1.4
