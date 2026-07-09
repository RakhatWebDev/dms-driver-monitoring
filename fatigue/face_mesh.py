"""MediaPipe Tasks API wrapper (FaceLandmarker).
Замена легаси mp.solutions.face_mesh для mediapipe >= 0.10.2x.

Интерфейс тот же: process(frame_bgr) -> dict с лендмарками в пикселях | None.
Модель face_landmarker.task (~3.7 MB) качается автоматически при первом запуске
и кладётся рядом с этим файлом (models/face_landmarker.task).
"""
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# Индексы лендмарков — та же 478-точечная топология, что и в mp.solutions
LEFT_EYE = [362, 385, 387, 263, 373, 380]   # p1..p6 для EAR
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [78, 13, 14, 308]                    # left, top, bottom, right — для MAR

# Для solvePnP (head pose): нос, подбородок, углы глаз, углы рта
POSE_IDS = [1, 152, 263, 33, 287, 57]
POSE_3D_MODEL = np.array([
    [0.0, 0.0, 0.0],        # nose tip
    [0.0, -63.6, -12.5],    # chin
    [-43.3, 32.7, -26.0],   # left eye outer corner
    [43.3, 32.7, -26.0],    # right eye outer corner
    [-28.9, -28.9, -24.1],  # left mouth corner
    [28.9, -28.9, -24.1],   # right mouth corner
], dtype=np.float64)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"


def _ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"[i] Downloading face_landmarker.task -> {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[i] Done.")
    return MODEL_PATH


class FaceMesh:
    """Drop-in замена старой обёртки. VIDEO mode: трекинг между кадрами,
    быстрее и стабильнее, чем детекция каждого кадра с нуля."""

    def __init__(self):
        model_path = _ensure_model()
        options = mp_vision.FaceLandmarkerOptions(
            # model_asset_buffer вместо model_asset_path: нативная C++ часть
            # MediaPipe не открывает пути с кириллицей (C:\...\Документы\...)
            base_options=mp_tasks.BaseOptions(
                model_asset_buffer=model_path.read_bytes(),
            ),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts_ms = -1

    def process(self, frame_bgr) -> dict | None:
        """Возвращает dict с лендмарками в пикселях или None, если лица нет."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode требует строго возрастающий timestamp в мс
        ts_ms = int((time.monotonic() - self._t0) * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        res = self.landmarker.detect_for_video(mp_image, ts_ms)
        if not res.face_landmarks:
            return None

        lm = res.face_landmarks[0]  # список NormalizedLandmark
        pts = np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float32)

        return {
            "all": pts,
            "left_eye": pts[LEFT_EYE],
            "right_eye": pts[RIGHT_EYE],
            "mouth": pts[MOUTH],
            "pose_2d": pts[POSE_IDS].astype(np.float64),
        }

    def close(self):
        self.landmarker.close()


if __name__ == "__main__":
    # Быстрый самотест: python -m fatigue.face_mesh (из корня проекта)
    fm = FaceMesh()
    cap = cv2.VideoCapture(0)
    print("[i] q — выход")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        lms = fm.process(frame)
        if lms is not None:
            for p in np.vstack([lms["left_eye"], lms["right_eye"], lms["mouth"]]):
                cv2.circle(frame, tuple(p.astype(int)), 2, (255, 200, 0), -1)
        else:
            cv2.putText(frame, "NO FACE", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("face_mesh selftest", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    fm.close()