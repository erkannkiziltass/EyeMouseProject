# -*- coding: utf-8 -*-
"""
Göz Kırpma Dedektörü — Tek Göz (Wink) Tespiti
Sol göz kırpma → Sol tıklama
Sağ göz kırpma → Sağ tıklama
Her iki göz birlikte kapanırsa tıklama yapılmaz.
"""

import sys
import time
import numpy as np
import cv2
import mediapipe as mp

from config import (
    EAR_THRESHOLD, LEFT_EYE_LANDMARKS, RIGHT_EYE_LANDMARKS,
    MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE,
    WINK_MIN_DURATION, WINK_MAX_DURATION, WINK_COOLDOWN,
    EAR_CALIBRATION_FRAMES, EAR_WINK_RATIO,
)


class BlinkDetector:
    """Göz başına wink tespiti yapan sınıf."""

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )

        self.left_baseline = None
        self.right_baseline = None
        self.calibration_frames = 0
        self._left_cal = []
        self._right_cal = []

        self.left_closed = False
        self.right_closed = False
        self.left_closed_start = 0.0
        self.right_closed_start = 0.0
        self.last_click_time = 0.0

        self.left_ear_smooth = []
        self.right_ear_smooth = []
        self.smooth_size = 3

    @staticmethod
    def calculate_ear(landmarks, eye_indices, frame_w, frame_h):
        points = []
        for idx in eye_indices:
            lm = landmarks[idx]
            points.append((int(lm.x * frame_w), int(lm.y * frame_h)))

        p1, p2, p3, p4, p5, p6 = points
        vertical1 = np.sqrt((p2[0] - p6[0]) ** 2 + (p2[1] - p6[1]) ** 2)
        vertical2 = np.sqrt((p3[0] - p5[0]) ** 2 + (p3[1] - p5[1]) ** 2)
        horizontal = np.sqrt((p1[0] - p4[0]) ** 2 + (p1[1] - p4[1]) ** 2)

        if horizontal == 0:
            return 0.3
        return (vertical1 + vertical2) / (2.0 * horizontal)

    def _smooth_ear(self, history, value):
        history.append(value)
        if len(history) > self.smooth_size:
            history.pop(0)
        return float(np.mean(history))

    def _left_threshold(self):
        if self.left_baseline is not None:
            return self.left_baseline * EAR_WINK_RATIO
        return EAR_THRESHOLD

    def _right_threshold(self):
        if self.right_baseline is not None:
            return self.right_baseline * EAR_WINK_RATIO
        return EAR_THRESHOLD

    def _is_calibrating(self):
        return self.calibration_frames < EAR_CALIBRATION_FRAMES

    def _update_calibration(self, left_ear, right_ear):
        self._left_cal.append(left_ear)
        self._right_cal.append(right_ear)
        self.calibration_frames += 1

        if self.calibration_frames >= EAR_CALIBRATION_FRAMES:
            self.left_baseline = float(np.median(self._left_cal))
            self.right_baseline = float(np.median(self._right_cal))
            print(f"  EAR kalibrasyonu: sol={self.left_baseline:.3f}, sag={self.right_baseline:.3f}")

    def process_frame(self, frame):
        result = {
            'left_ear': 0.0,
            'right_ear': 0.0,
            'avg_ear': 0.0,
            'eyes_closed': False,
            'blink_event': None,
            'face_detected': False,
            'landmarks': None,
            'calibrating': self._is_calibrating(),
        }

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_h, frame_w = frame.shape[:2]

        mesh_results = self.face_mesh.process(frame_rgb)
        if not mesh_results.multi_face_landmarks:
            return result

        face_landmarks = mesh_results.multi_face_landmarks[0]
        result['face_detected'] = True
        result['landmarks'] = face_landmarks

        left_ear = self.calculate_ear(
            face_landmarks.landmark, LEFT_EYE_LANDMARKS, frame_w, frame_h
        )
        right_ear = self.calculate_ear(
            face_landmarks.landmark, RIGHT_EYE_LANDMARKS, frame_w, frame_h
        )

        left_ear = self._smooth_ear(self.left_ear_smooth, left_ear)
        right_ear = self._smooth_ear(self.right_ear_smooth, right_ear)

        result['left_ear'] = left_ear
        result['right_ear'] = right_ear
        result['avg_ear'] = (left_ear + right_ear) / 2.0

        if self._is_calibrating():
            self._update_calibration(left_ear, right_ear)
            return result

        left_thresh = self._left_threshold()
        right_thresh = self._right_threshold()
        open_margin = 0.85  # diger goz acik sayilmasi icin

        left_is_closed = left_ear < left_thresh
        right_is_closed = right_ear < right_thresh
        result['eyes_closed'] = left_is_closed and right_is_closed

        current_time = time.time()
        blink_event = None

        # Sol göz wink
        if left_is_closed and not self.left_closed:
            self.left_closed = True
            self.left_closed_start = current_time
        elif not left_is_closed and self.left_closed:
            duration = current_time - self.left_closed_start
            other_open = right_ear >= right_thresh * open_margin
            if WINK_MIN_DURATION <= duration <= WINK_MAX_DURATION and other_open:
                blink_event = 'left_click'
            self.left_closed = False

        # Sağ göz wink (sol wink yoksa)
        if blink_event is None:
            if right_is_closed and not self.right_closed:
                self.right_closed = True
                self.right_closed_start = current_time
            elif not right_is_closed and self.right_closed:
                duration = current_time - self.right_closed_start
                other_open = left_ear >= left_thresh * open_margin
                if WINK_MIN_DURATION <= duration <= WINK_MAX_DURATION and other_open:
                    blink_event = 'right_click'
                self.right_closed = False

        # Cooldown
        if blink_event and (current_time - self.last_click_time) >= WINK_COOLDOWN:
            result['blink_event'] = blink_event
            self.last_click_time = current_time
        elif blink_event:
            result['blink_event'] = None

        return result

    def draw_debug_info(self, frame, result):
        h, w = frame.shape[:2]

        if result.get('calibrating'):
            cv2.putText(frame, f"EAR kalibrasyonu... {self.calibration_frames}/{EAR_CALIBRATION_FRAMES}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.putText(frame, "Gozlerinizi acik tutun", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
            return frame

        left_t = self._left_threshold()
        right_t = self._right_threshold()

        left_col = (0, 0, 255) if result['left_ear'] < left_t else (0, 255, 0)
        right_col = (0, 0, 255) if result['right_ear'] < right_t else (0, 255, 0)

        cv2.putText(frame, f"Sol EAR: {result['left_ear']:.3f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, left_col, 2)
        cv2.putText(frame, f"Sag EAR: {result['right_ear']:.3f}", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, right_col, 2)

        if result['blink_event']:
            event_text = {
                'left_click': "SOL GOZ KIRPMA -> SOL TIK",
                'right_click': "SAG GOZ KIRPMA -> SAG TIK",
            }.get(result['blink_event'], "")
            cv2.putText(frame, event_text, (w // 2 - 180, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)

        if result['landmarks']:
            landmarks = result['landmarks'].landmark
            for idx in LEFT_EYE_LANDMARKS:
                lm = landmarks[idx]
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 2, (255, 180, 0), -1)
            for idx in RIGHT_EYE_LANDMARKS:
                lm = landmarks[idx]
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 2, (0, 180, 255), -1)

        return frame

    def release(self):
        self.face_mesh.close()


if __name__ == "__main__":
    print("Tek Goz Kirpma (Wink) Testi")
    print("=" * 50)
    print("Sol goz kirp = sol tik | Sag goz kirp = sag tik")
    print("Webcam aciliyor... (q = cikis)")

    detector = BlinkDetector()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("HATA: Webcam acilamadi!")
        sys.exit(1)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        result = detector.process_frame(frame)

        if result['blink_event'] == 'left_click':
            print("  >> SOL TIKLAMA")
        elif result['blink_event'] == 'right_click':
            print("  >> SAG TIKLAMA")

        frame = detector.draw_debug_info(frame, result)
        cv2.imshow("Wink Testi", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.release()
