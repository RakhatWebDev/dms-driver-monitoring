"""Детекция ремня безопасности через классический CV (без нейросети).
Ремень = устойчивая диагональная линия через грудь. Zero-shot YOLO её видит
плохо, а Canny + HoughLinesP ловит железно.

ROI груди берём ниже лица (по bbox лендмарков), ищем длинные линии под
углом 20–70°, с temporal smoothing (K из M кадров).
"""
import time
from collections import deque

import cv2
import numpy as np


class SeatbeltDetector:
    def __init__(self, cfg: dict):
        s = cfg.get("seatbelt", {})
        self.enabled = s.get("enabled", True)
        self.absent_sec = s.get("absent_sec", 5.0)
        self.min_angle = s.get("min_angle_deg", 20)
        self.max_angle = s.get("max_angle_deg", 70)
        self.canny_lo = s.get("canny_low", 50)
        self.canny_hi = s.get("canny_high", 150)
        self.min_line_frac = s.get("min_line_length_frac", 0.35)  # доля высоты ROI
        self.smooth_m = s.get("smooth_window", 7)
        self.smooth_k = s.get("smooth_min_hits", 3)

        self._hist = deque(maxlen=self.smooth_m)
        self._last_seen = time.time()
        self._last_line = None  # (x1,y1,x2,y2) для отрисовки

    def _chest_roi(self, frame, face_pts):
        """ROI груди: полоса ниже лица. face_pts — все лендмарки лица (в пикселях)
        или None. Если лица нет, берём нижнюю половину кадра по центру."""
        h, w = frame.shape[:2]
        if face_pts is not None:
            ys = face_pts[:, 1]
            xs = face_pts[:, 0]
            face_bottom = int(ys.max())
            cx = int(xs.mean())
            face_w = int(xs.max() - xs.min())
            x1 = max(0, cx - face_w)
            x2 = min(w, cx + face_w)
            y1 = min(h - 1, face_bottom + int(0.1 * h))
            y2 = min(h, y1 + int(0.45 * h))
        else:
            x1, x2 = int(0.2 * w), int(0.8 * w)
            y1, y2 = int(0.5 * h), h
        if y2 <= y1 or x2 <= x1:
            return None, (0, 0, 0, 0)
        return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

    def update(self, frame, ts: float, face_pts=None) -> dict:
        """Возвращает {belt_on, events, roi, line}."""
        if not self.enabled:
            return {"belt_on": True, "events": [], "roi": None, "line": None}

        roi, (rx1, ry1, rx2, ry2) = self._chest_roi(frame, face_pts)
        found = False
        line_abs = None

        if roi is not None and roi.size > 0:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(gray, self.canny_lo, self.canny_hi)
            roi_h = roi.shape[0]
            min_len = int(self.min_line_frac * roi_h)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                                    minLineLength=min_len, maxLineGap=20)
            if lines is not None:
                for lx1, ly1, lx2, ly2 in lines.reshape(-1, 4):
                    angle = abs(np.degrees(np.arctan2(ly2 - ly1, lx2 - lx1)))
                    if angle > 90:
                        angle = 180 - angle
                    if self.min_angle <= angle <= self.max_angle:
                        found = True
                        line_abs = (lx1 + rx1, ly1 + ry1, lx2 + rx1, ly2 + ry1)
                        break

        self._hist.append(found)
        confirmed = sum(self._hist) >= self.smooth_k

        events = []
        if confirmed:
            self._last_seen = ts
            self._last_line = line_abs
        elif ts - self._last_seen > self.absent_sec:
            events.append("NO_SEATBELT")
            self._last_line = None

        return {"belt_on": confirmed, "events": events,
                "roi": (rx1, ry1, rx2, ry2), "line": self._last_line}
