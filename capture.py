"""
Поток захвата кадров с камеры.

Кадры пишутся в очередь с maxlen=1 - обработка всегда видит самый
свежий кадр, старые кадры просто отбрасываются, лаг не накапливается.
"""

import threading
import time
from collections import deque

import cv2


class FrameGrabber:
    """Читает кадры с камеры в отдельном потоке.

    Хранится только последний кадр (deque(maxlen=1)). Потребитель
    вызывает read(), не блокируясь на I/O камеры.
    """

    def __init__(self, cfg: dict):
        self.index = cfg.get("index", 0)
        self.width = cfg.get("width", 640)
        self.height = cfg.get("height", 480)
        self.fps = cfg.get("fps", 30)

        self._cap = None
        self._queue = deque(maxlen=1)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None

    def start(self):
        self._cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self.index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Не удалось открыть камеру с индексом {self.index}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            timestamp = time.time()
            with self._lock:
                self._queue.append((timestamp, frame))

    def read(self):
        """Вернуть последний (timestamp, frame) или None, если кадров ещё не было."""
        with self._lock:
            if not self._queue:
                return None
            return self._queue[-1]

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
