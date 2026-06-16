# -*- coding: utf-8 -*-
"""
Göz ile Fare Kontrol Sistemi - Ana Uygulama
Webcam kullanarak gözle fare imlecini hareket ettirir ve göz kırpma ile tıklama yapar.
Tkinter GUI kontrol paneli ile yönetilir.
"""

import os
import sys

# Windows'ta stdout encoding'i UTF-8'e zorla (Türkçe/Unicode karakterler için)
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ('utf-8', 'utf8'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import pyautogui
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT,
    SMOOTHING_FACTOR, MIN_MOVEMENT_THRESHOLD, MAX_MOUSE_SPEED,
    MOUSE_SENSITIVITY_X, MOUSE_SENSITIVITY_Y,
    CALIBRATION_FILE, GUI_WINDOW_TITLE
)
from gaze_estimator import GazeEstimator
from blink_detector import BlinkDetector
from calibration import CalibrationSystem

# PyAutoGUI güvenlik ayarları
pyautogui.FAILSAFE = True  # Sol üst köşeye fareyi taşıyınca durur
pyautogui.PAUSE = 0.01  # Komutlar arası minimum bekleme


class EyeMouseController:
    """
    Ana göz-fare kontrol sınıfı.
    Tüm modülleri birleştirir ve GUI kontrol paneli sağlar.
    """

    def __init__(self):
        # Durum değişkenleri
        self.is_running = False
        self.is_tracking = False
        self.show_debug = True
        self.cap = None

        # Ekran boyutları
        self.screen_width, self.screen_height = pyautogui.size()
        print(f"Ekran boyutu: {self.screen_width}x{self.screen_height}")

        # Modüller
        self.gaze_estimator = None
        self.blink_detector = None
        self.calibration = None

        # Ayarlar
        self.sensitivity_x = MOUSE_SENSITIVITY_X
        self.sensitivity_y = MOUSE_SENSITIVITY_Y
        self.smoothing = SMOOTHING_FACTOR
        self.mouse_enabled = False
        self.click_enabled = False

        # İstatistikler
        self.fps = 0
        self.frame_count = 0
        self.fps_start_time = time.time()

        # Threading
        self.tracking_thread = None
        self.lock = threading.Lock()

    def initialize(self):
        """Tüm modülleri başlatır."""
        print("\n" + "=" * 60)
        print("  GÖZ İLE FARE KONTROL SİSTEMİ BAŞLATILIYOR...")
        print("=" * 60)

        # GazeEstimator
        print("\n[1/3] Gaze Estimator yükleniyor...")
        self.gaze_estimator = GazeEstimator()
        self.gaze_estimator.set_screen_size(self.screen_width, self.screen_height)

        # BlinkDetector
        print("[2/3] Blink Detector yükleniyor...")
        self.blink_detector = BlinkDetector()

        # Kalibrasyon
        print("[3/3] Kalibrasyon kontrol ediliyor...")
        self.calibration = CalibrationSystem(gaze_estimator=self.gaze_estimator)

        if os.path.exists(CALIBRATION_FILE):
            if self.calibration.load_calibration():
                self.calibration.apply_to_estimator(self.gaze_estimator)
                print("  Önceki kalibrasyon yüklendi.")
            else:
                print("  Kalibrasyon yüklenemedi, yeniden kalibrasyon gerekli.")
        else:
            print("  Kalibrasyon bulunamadı. Kontrol panelinden kalibrasyon yapın.")

        print("\n  NOT: İlk kullanımda mutlaka kalibrasyon yapın.")

        print("\n" + "=" * 60)
        print("  Başlatma tamamlandı! GUI açılıyor...")
        print("=" * 60)

    def start_webcam(self):
        """Webcam'i başlatır."""
        if self.cap is not None and self.cap.isOpened():
            return True

        self.cap = cv2.VideoCapture(CAMERA_INDEX)

        if not self.cap.isOpened():
            print("HATA: Webcam açılamadı!")
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        print(f"Webcam açıldı (Kamera {CAMERA_INDEX})")
        return True

    def stop_webcam(self):
        """Webcam'i kapatır."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            print("Webcam kapatıldı.")

    def tracking_loop(self):
        """Ana izleme döngüsü (ayrı thread'de çalışır)."""
        print("İzleme döngüsü başladı...")

        while self.is_tracking:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(0.1)
                continue

            ret, frame = self.cap.read()
            if not ret:
                continue

            # Ayna efekti
            frame = cv2.flip(frame, 1)

            # Gaze tahmini
            gaze_result = self.gaze_estimator.process_frame(frame)

            # Göz kırpma tespiti
            blink_result = self.blink_detector.process_frame(frame)

            # Fare hareketi
            if self.mouse_enabled and gaze_result['face_detected']:
                screen_x = gaze_result['screen_x']
                screen_y = gaze_result['screen_y']

                # Hassasiyet uygula
                center_x = self.screen_width / 2
                center_y = self.screen_height / 2
                screen_x = center_x + (screen_x - center_x) * self.sensitivity_x
                screen_y = center_y + (screen_y - center_y) * self.sensitivity_y

                # Sınırları kontrol et
                screen_x = max(0, min(self.screen_width - 1, screen_x))
                screen_y = max(0, min(self.screen_height - 1, screen_y))

                # Minimum hareket eşiği
                current_x, current_y = pyautogui.position()
                dx = abs(screen_x - current_x)
                dy = abs(screen_y - current_y)

                if dx > MIN_MOVEMENT_THRESHOLD or dy > MIN_MOVEMENT_THRESHOLD:
                    # Hız limiti
                    if dx > MAX_MOUSE_SPEED:
                        screen_x = current_x + np.sign(screen_x - current_x) * MAX_MOUSE_SPEED
                    if dy > MAX_MOUSE_SPEED:
                        screen_y = current_y + np.sign(screen_y - current_y) * MAX_MOUSE_SPEED

                    try:
                        pyautogui.moveTo(int(screen_x), int(screen_y), _pause=False)
                    except pyautogui.FailSafeException:
                        print("\n GÜVENLIK: Fare sol üst köşede! İzleme durduruluyor.")
                        self.is_tracking = False
                        break

            # Tıklama (sol göz = sol tık, sağ göz = sağ tık)
            if self.click_enabled and blink_result['blink_event']:
                try:
                    if blink_result['blink_event'] == 'left_click':
                        pyautogui.click(_pause=False)
                    elif blink_result['blink_event'] == 'right_click':
                        pyautogui.rightClick(_pause=False)
                except pyautogui.FailSafeException:
                    self.is_tracking = False
                    break

            # FPS hesapla
            self.frame_count += 1
            elapsed = time.time() - self.fps_start_time
            if elapsed >= 1.0:
                self.fps = self.frame_count / elapsed
                self.frame_count = 0
                self.fps_start_time = time.time()

            # Debug penceresi
            if self.show_debug:
                frame = self.gaze_estimator.draw_debug_info(frame, gaze_result)
                frame = self.blink_detector.draw_debug_info(frame, blink_result)

                # FPS göster
                cv2.putText(frame, f"FPS: {self.fps:.1f}",
                            (frame.shape[1] - 130, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Durum göstergesi
                status_color = (0, 255, 0) if self.mouse_enabled else (0, 0, 255)
                status_text = "FARE: AKTIF" if self.mouse_enabled else "FARE: DEAKTIF"
                cv2.putText(frame, status_text,
                            (frame.shape[1] - 200, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

                cv2.imshow("Goz Takip - Debug", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.is_tracking = False
                    break
                elif key == ord('m'):
                    self.mouse_enabled = not self.mouse_enabled
                elif key == ord('c'):
                    self.click_enabled = not self.click_enabled

        cv2.destroyAllWindows()
        print("İzleme döngüsü sonlandı.")

    def start_tracking(self):
        """İzlemeyi başlatır."""
        if self.is_tracking:
            return

        if not self.start_webcam():
            return

        self.is_tracking = True
        self.tracking_thread = threading.Thread(target=self.tracking_loop, daemon=True)
        self.tracking_thread.start()

    def stop_tracking(self):
        """İzlemeyi durdurur."""
        self.is_tracking = False
        if self.tracking_thread:
            self.tracking_thread.join(timeout=3)
        try:
            cv2.destroyWindow("Goz Takip - Debug")
        except cv2.error:
            pass

    def prepare_webcam_for_calibration(self):
        """Kalibrasyon öncesi webcam'i yeniden açar ve tamponu temizler."""
        self.stop_tracking()
        self.stop_webcam()
        time.sleep(0.4)

        if not self.start_webcam():
            return False

        for _ in range(20):
            self.cap.read()
        time.sleep(0.15)
        return True

    def run_calibration_process(self, num_points=25):
        """Kalibrasyon prosedürünü başlatır (arka plan thread'inde çalışır)."""
        self.calibration_result = None  # None = devam ediyor
        self.stop_tracking()
        time.sleep(0.5)

        try:
            if not self.start_webcam():
                self.calibration_result = False
                return

            success = self.calibration.run_calibration(self.cap, num_points=num_points)
            if success:
                self.calibration.apply_to_estimator(self.gaze_estimator)
                if hasattr(self.gaze_estimator, 'reset_smoothing'):
                    self.gaze_estimator.reset_smoothing()

            # Sonucu GUI'nin okuyacağı değişkene yaz
            self.calibration_result = success
        except Exception as e:
            import traceback
            print("HATA: Kalibrasyon arka plan islemi sirasinda hata olustu:")
            traceback.print_exc()
            self.calibration_result = False

    def run_calibration_sync(self):
        """Kalibrasyonu ana thread'de çalıştırır. (success, error_msg) döner."""
        try:
            if not self.prepare_webcam_for_calibration():
                return False, "Webcam açılamadı"

            self.gaze_estimator.clear_calibration()
            success = self.calibration.run_calibration(self.cap)

            if success:
                self.calibration.apply_to_estimator(self.gaze_estimator)
                if hasattr(self.gaze_estimator, 'reset_smoothing'):
                    self.gaze_estimator.reset_smoothing()
                return True, None

            err = self.calibration.last_error or "Kalibrasyon tamamlanamadi"
            return False, err
        except Exception as e:
            import traceback
            traceback.print_exc()
            return False, str(e)
        finally:
            try:
                cv2.destroyWindow("Kalibrasyon")
            except cv2.error:
                pass

    def cleanup(self):
        """Kaynakları temizler."""
        self.stop_tracking()
        self.stop_webcam()
        if self.gaze_estimator:
            self.gaze_estimator.release()
        if self.blink_detector:
            self.blink_detector.release()


class ControlPanelGUI:
    """
    Tkinter tabanlı kontrol paneli GUI'si.
    """

    def __init__(self, controller: EyeMouseController):
        self.controller = controller

        # Ana pencere
        self.root = tk.Tk()
        self.root.title(GUI_WINDOW_TITLE)
        self.root.geometry("420x620")
        self.root.resizable(False, False)
        self.root.configure(bg="#1a1a2e")

        # Stil
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self._configure_styles()

        # UI oluştur
        self._create_ui()

        # Pencere kapanma
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)

        # Durum güncelleme
        self._update_status()

    def _configure_styles(self):
        """Tkinter stillerini yapılandırır."""
        # Frame stili
        self.style.configure("Dark.TFrame", background="#1a1a2e")
        self.style.configure("Card.TFrame", background="#16213e")

        # Label stili
        self.style.configure("Title.TLabel",
                             background="#1a1a2e",
                             foreground="#e94560",
                             font=("Segoe UI", 18, "bold"))
        self.style.configure("Subtitle.TLabel",
                             background="#1a1a2e",
                             foreground="#a8a8a8",
                             font=("Segoe UI", 10))
        self.style.configure("Status.TLabel",
                             background="#16213e",
                             foreground="#0f3460",
                             font=("Segoe UI", 11))
        self.style.configure("Info.TLabel",
                             background="#16213e",
                             foreground="#c4c4c4",
                             font=("Segoe UI", 10))

        # Button stili
        self.style.configure("Start.TButton",
                             font=("Segoe UI", 12, "bold"),
                             padding=(20, 10))
        self.style.configure("Action.TButton",
                             font=("Segoe UI", 10),
                             padding=(15, 8))

        # Scale stili
        self.style.configure("TScale", background="#16213e")

    def _create_ui(self):
        """UI bileşenlerini oluşturur."""
        main_frame = ttk.Frame(self.root, style="Dark.TFrame")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # === Başlık ===
        ttk.Label(main_frame, text="👁 Göz Fare Kontrolü",
                  style="Title.TLabel").pack(pady=(0, 2))
        ttk.Label(main_frame, text="Gözlerinizle fareyi kontrol edin",
                  style="Subtitle.TLabel").pack(pady=(0, 15))

        # === Durum Kartı ===
        status_frame = ttk.Frame(main_frame, style="Card.TFrame")
        status_frame.pack(fill=tk.X, pady=(0, 10))
        status_frame.configure(padding=12)

        self.status_label = ttk.Label(status_frame, text="⏹ Durdu",
                                      style="Status.TLabel")
        self.status_label.pack()

        self.fps_label = ttk.Label(status_frame, text="FPS: --",
                                   style="Info.TLabel")
        self.fps_label.pack(pady=(5, 0))

        self.face_label = ttk.Label(status_frame, text="Yüz: --",
                                    style="Info.TLabel")
        self.face_label.pack()

        # === Kontrol Butonları ===
        btn_frame = ttk.Frame(main_frame, style="Dark.TFrame")
        btn_frame.pack(fill=tk.X, pady=(5, 10))

        self.start_btn = ttk.Button(btn_frame, text="> Başlat",
                                     style="Start.TButton",
                                     command=self._toggle_tracking)
        self.start_btn.pack(fill=tk.X, pady=(0, 5))

        # Fare ve tıklama toggle'ları
        toggle_frame = ttk.Frame(main_frame, style="Dark.TFrame")
        toggle_frame.pack(fill=tk.X, pady=(0, 10))

        self.mouse_var = tk.BooleanVar(value=False)
        self.mouse_cb = ttk.Checkbutton(
            toggle_frame, text=" Fare Hareketi Aktif",
            variable=self.mouse_var,
            command=self._toggle_mouse
        )
        self.mouse_cb.pack(anchor=tk.W, pady=2)

        self.click_var = tk.BooleanVar(value=False)
        self.click_cb = ttk.Checkbutton(
            toggle_frame, text="👁 Göz Kırpma Tıklama (Sol/Sağ Wink)",
            variable=self.click_var,
            command=self._toggle_click
        )
        self.click_cb.pack(anchor=tk.W, pady=2)

        self.debug_var = tk.BooleanVar(value=True)
        self.debug_cb = ttk.Checkbutton(
            toggle_frame, text="🔍 Debug Penceresi",
            variable=self.debug_var,
            command=self._toggle_debug
        )
        self.debug_cb.pack(anchor=tk.W, pady=2)

        # === Ayarlar ===
        settings_label = ttk.Label(main_frame, text="⚙ Ayarlar",
                                    style="Subtitle.TLabel")
        settings_label.pack(anchor=tk.W, pady=(10, 5))

        # Hassasiyet
        sens_frame = ttk.Frame(main_frame, style="Card.TFrame")
        sens_frame.pack(fill=tk.X, pady=(0, 5))
        sens_frame.configure(padding=8)

        ttk.Label(sens_frame, text="Hassasiyet:", style="Info.TLabel").pack(anchor=tk.W)
        self.sens_var = tk.DoubleVar(value=1.0)
        self.sens_scale = ttk.Scale(sens_frame, from_=0.5, to=3.0,
                                     variable=self.sens_var,
                                     orient=tk.HORIZONTAL,
                                     command=self._update_sensitivity)
        self.sens_scale.pack(fill=tk.X)
        self.sens_value_label = ttk.Label(sens_frame, text="1.0x", style="Info.TLabel")
        self.sens_value_label.pack()

        # Smoothing
        smooth_frame = ttk.Frame(main_frame, style="Card.TFrame")
        smooth_frame.pack(fill=tk.X, pady=(0, 5))
        smooth_frame.configure(padding=8)

        ttk.Label(smooth_frame, text="Yumuşaklık:", style="Info.TLabel").pack(anchor=tk.W)
        self.smooth_var = tk.DoubleVar(value=SMOOTHING_FACTOR)
        self.smooth_scale = ttk.Scale(smooth_frame, from_=0.05, to=0.9,
                                       variable=self.smooth_var,
                                       orient=tk.HORIZONTAL,
                                       command=self._update_smoothing)
        self.smooth_scale.pack(fill=tk.X)
        self.smooth_value_label = ttk.Label(smooth_frame,
                                             text=f"{SMOOTHING_FACTOR:.2f}",
                                             style="Info.TLabel")
        self.smooth_value_label.pack()

        # === Alt Butonlar ===
        bottom_frame = ttk.Frame(main_frame, style="Dark.TFrame")
        bottom_frame.pack(fill=tk.X, pady=(10, 0))

        self.cal_btn = ttk.Button(bottom_frame, text=" Kalibrasyon",
                                   style="Action.TButton",
                                   command=self._start_calibration)
        self.cal_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))

        quit_btn = ttk.Button(bottom_frame, text="❌ Çıkış",
                              style="Action.TButton",
                              command=self._on_closing)
        quit_btn.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=(5, 0))

        # === Kısayol Bilgisi ===
        shortcut_label = ttk.Label(
            main_frame,
            text="Kısayollar: M=Fare, C=Tıklama, Q=Çıkış (debug penceresinde)",
            style="Subtitle.TLabel"
        )
        shortcut_label.pack(pady=(10, 0))

    def _toggle_tracking(self):
        """İzlemeyi başlat/durdur."""
        if self.controller.is_tracking:
            self.controller.stop_tracking()
            self.start_btn.configure(text="> Başlat")
        else:
            self.controller.start_tracking()
            self.start_btn.configure(text="⏹ Durdur")

    def _toggle_mouse(self):
        """Fare hareketini aç/kapat."""
        self.controller.mouse_enabled = self.mouse_var.get()

    def _toggle_click(self):
        """Tıklamayı aç/kapat."""
        self.controller.click_enabled = self.click_var.get()

    def _toggle_debug(self):
        """Debug penceresini aç/kapat."""
        self.controller.show_debug = self.debug_var.get()
        if not self.debug_var.get():
            cv2.destroyAllWindows()

    def _update_sensitivity(self, val):
        """Hassasiyet ayarını günceller."""
        value = float(val)
        self.controller.sensitivity_x = value
        self.controller.sensitivity_y = value
        self.sens_value_label.configure(text=f"{value:.1f}x")

    def _update_smoothing(self, val):
        """Smoothing ayarını günceller."""
        value = float(val)
        if self.controller.gaze_estimator:
            self.controller.gaze_estimator.smoothing_factor = value
        self.smooth_value_label.configure(text=f"{value:.2f}")

    def _start_calibration(self):
        """9 veya 25 noktalı seçenek modal'ı açar, ardından kalibrasyonu başlatır."""
        self._show_calibration_picker()

    def _show_calibration_picker(self):
        """Şık modal: 9 nokta (hızlı) veya 25 nokta (hassas) seçimi."""
        popup = tk.Toplevel(self.root)
        popup.title("Kalibrasyon Modu")
        popup.configure(bg="#0f0f1a")
        popup.resizable(False, False)
        popup.grab_set()  # modal davranış

        pw, ph = 440, 320
        self.root.update_idletasks()
        rx = self.root.winfo_rootx() + (self.root.winfo_width()  - pw) // 2
        ry = self.root.winfo_rooty() + (self.root.winfo_height() - ph) // 2
        popup.geometry(f"{pw}x{ph}+{rx}+{ry}")

        tk.Label(
            popup, text="Kalibrasyon Modunu Seçin",
            bg="#0f0f1a", fg="#e0e0e0",
            font=("Segoe UI", 14, "bold")
        ).pack(pady=(22, 4))

        tk.Label(
            popup, text="Iris geometrisi tabanlı kalibrasyon (model gerekmez)",
            bg="#0f0f1a", fg="#7a7a9a",
            font=("Segoe UI", 9)
        ).pack(pady=(0, 18))

        btn_frame = tk.Frame(popup, bg="#0f0f1a")
        btn_frame.pack()

        def _launch(n):
            popup.destroy()
            self.controller.calibration_result = None
            threading.Thread(
                target=self.controller.run_calibration_process,
                kwargs={"num_points": n},
                daemon=True
            ).start()
            self.root.after(500, self._check_calibration_done)

        btn9 = tk.Button(
            btn_frame,
            text="  9 Noktalı\n(3x3 -- Hızlı, ~15 sn)",
            command=lambda: _launch(9),
            bg="#1a2a3a", fg="#00d4ff",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT, cursor="hand2",
            width=16, height=3, bd=0
        )
        btn9.grid(row=0, column=0, padx=14, pady=6)

        btn25 = tk.Button(
            btn_frame,
            text="  25 Noktalı\n(5x5 -- Hassas, ~42 sn)",
            command=lambda: _launch(25),
            bg="#1a3a2a", fg="#00ff88",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT, cursor="hand2",
            width=16, height=3, bd=0
        )
        btn25.grid(row=0, column=1, padx=14, pady=6)

        for btn, hov_bg, hov_fg, orig_bg, orig_fg in [
            (btn9,  "#00d4ff", "#0f0f1a", "#1a2a3a", "#00d4ff"),
            (btn25, "#00ff88", "#0f0f1a", "#1a3a2a", "#00ff88"),
        ]:
            btn.bind("<Enter>",
                     lambda e, b=btn, bg=hov_bg, fg=hov_fg: b.config(bg=bg, fg=fg))
            btn.bind("<Leave>",
                     lambda e, b=btn, bg=orig_bg, fg=orig_fg: b.config(bg=bg, fg=fg))

        tk.Button(
            popup, text="İptal",
            command=popup.destroy,
            bg="#0f0f1a", fg="#555577",
            font=("Segoe UI", 9),
            relief=tk.FLAT, cursor="hand2", bd=0
        ).pack(pady=(14, 0))

    def _check_calibration_done(self):
        """Kalibrasyon thread'i bitince ana thread'den messagebox gösterir."""
        result = getattr(self.controller, 'calibration_result', None)
        if result is None:
            # Henüz devam ediyor, 500ms sonra tekrar kontrol et
            self.root.after(500, self._check_calibration_done)
            return
        # Kalibrasyon tamamlandı -- sonucu göster
        if result:
            messagebox.showinfo("Kalibrasyon", "✅ Kalibrasyon başarıyla tamamlandı!")
        else:
            messagebox.showwarning("Kalibrasyon",
                                   "Kalibrasyon iptal edildi veya başarısız oldu.")
        self.controller.calibration_result = None  # tekrar sıfırla

    def _update_status(self):
        """Durum bilgilerini periyodik olarak günceller."""
        if self.controller.is_tracking:
            self.status_label.configure(text="> Çalışıyor", foreground="#00ff88")
            self.fps_label.configure(text=f"FPS: {self.controller.fps:.1f}")
        else:
            self.status_label.configure(text="⏹ Durdu", foreground="#e94560")
            self.fps_label.configure(text="FPS: --")

        # 500ms aralıklarla güncelle
        self.root.after(500, self._update_status)

    def _on_closing(self):
        """Pencere kapanırken temizlik yapar."""
        self.controller.cleanup()
        self.root.destroy()

    def run(self):
        """GUI'yi başlatır."""
        self.root.mainloop()


def main():
    """Ana giriş noktası."""
    print("\n" + "=" * 60)
    print("  GÖZ İLE FARE KONTROL SİSTEMİ")
    print("  Geometrik Iris Takip Tabanlı")
    print("=" * 60)

    # Controller oluştur ve başlat
    controller = EyeMouseController()
    controller.initialize()

    # GUI başlat
    gui = ControlPanelGUI(controller)
    gui.run()


if __name__ == "__main__":
    main()
