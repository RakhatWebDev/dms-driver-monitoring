"""Zero-shot детекция нарушений через YOLO-World.
Классы задаются текстом, без дообучения. Инференс раз в N кадров,
temporal smoothing (K из M) гасит ложные срабатывания, пространственная логика
привязывает сигарету к зоне рта. Ремень определяется по диагональной лямке
через грудь — это то, что zero-shot реально видит (сам "seat belt" — плохо).

Первый запуск качает yolov8s-worldv2.pt (~50 MB) автоматически.
"""
import time
from collections import deque

import numpy as np

# текстовые промпты -> нормализованный тип события.
# Для ремня используем визуально-конкретный промпт: диагональная лямка через грудь.
PROMPTS = ["cell phone", "cigarette"]
PROMPT_TO_EVENT = {
    "cell phone": "PHONE",
    "cigarette": "CIGARETTE",
}
EVENTS = ("PHONE", "CIGARETTE")


def _bbox_center(xyxy):
    x1, y1, x2, y2 = xyxy
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])


class ViolationDetector:
    def __init__(self, cfg: dict, mouth_getter=None):
        v = cfg.get("violations", {})
        self.every_n = v.get("infer_every_n_frames", 5)
        self.conf = v.get("conf", 0.30)
        # пер-классовые пороги: телефон детектится уверенно (0.8+) — режем ложняки
        # высоким порогом; сигарета сложнее — порог ниже
        self.conf_per_class = v.get("conf_per_class", {"PHONE": 0.45, "CIGARETTE": 0.30})
        self.imgsz = v.get("imgsz", 960)   # выше дефолтных 640 — мелкие объекты (сигарета)
        self.smooth_m = v.get("smooth_window", 5)
        self.smooth_k = v.get("smooth_min_hits", 3)
        self.model_name = v.get("model", "yolov8s-worldv2.pt")

        # авто-выбор устройства: GPU если доступен, иначе CPU
        try:
            import torch
            self.device = 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            self.device = "cpu"

        self._frame_i = 0
        self._last_dets = []
        self._history = {evt: deque(maxlen=self.smooth_m) for evt in EVENTS}
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from ultralytics import YOLOWorld
            self._model = YOLOWorld(self.model_name)
            self._model.set_classes(PROMPTS)
        return self._model

    def update(self, frame, ts: float, mouth_pts=None) -> dict:
        """Вызывать каждый кадр. Реально инферит раз в every_n кадров,
        между инференсами возвращает сглаженный результат.
        mouth_pts — 4 точки рта для привязки сигареты (опционально)."""
        self._frame_i += 1
        run = (self._frame_i % self.every_n == 0)

        if run:
            model = self._ensure_model()
            res = model.predict(frame, conf=self.conf, verbose=False,
                                imgsz=self.imgsz, device=self.device)[0]
            hits = {evt: False for evt in EVENTS}
            dets = []
            for box in res.boxes:
                cls_name = PROMPTS[int(box.cls)]
                evt = PROMPT_TO_EVENT[cls_name]
                conf_val = float(box.conf)
                # пер-классовый порог уверенности
                if conf_val < self.conf_per_class.get(evt, self.conf):
                    continue
                xyxy = box.xyxy[0].cpu().numpy()

                # сигарета: только рядом со ртом
                if evt == "CIGARETTE" and mouth_pts is not None:
                    mouth_c = mouth_pts.mean(axis=0)
                    if np.linalg.norm(_bbox_center(xyxy) - mouth_c) > 120:
                        continue

                hits[evt] = True
                # ремень не рисуем красным боксом — это "всё ок", не нарушение
                dets.append((evt, xyxy, conf_val))

            for evt in EVENTS:
                self._history[evt].append(hits[evt])
            self._last_dets = dets

        # --- temporal smoothing: K из M ---
        confirmed = {evt: sum(self._history[evt]) >= self.smooth_k for evt in EVENTS}

        events = []
        if confirmed["PHONE"]:
            events.append("PHONE")
        if confirmed["CIGARETTE"]:
            events.append("CIGARETTE")

        return {"events": events, "detections": self._last_dets,
                "confirmed": confirmed}
