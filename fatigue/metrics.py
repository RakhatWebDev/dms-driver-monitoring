"""Метрики усталости: EAR, MAR, PERCLOS, моргания, микросон, зевота.

Функции ear()/mar() принимают ГОТОВЫЕ СРЕЗЫ точек из FaceMesh.process():
  ear(lms["left_eye"]), mar(lms["mouth"]).
FatigueTracker хранит состояние по скользящим окнам и умеет калиброваться.
"""
import time
from collections import deque

import numpy as np


def _dist(a, b) -> float:
    return float(np.linalg.norm(a - b))


def ear(eye_pts: np.ndarray) -> float:
    """eye_pts: 6 точек [p1..p6] (срез left_eye / right_eye).
    EAR = (|p2-p6| + |p3-p5|) / (2*|p1-p4|)."""
    p1, p2, p3, p4, p5, p6 = eye_pts
    horizontal = 2.0 * _dist(p1, p4)
    if horizontal == 0:
        return 0.0
    return (_dist(p2, p6) + _dist(p3, p5)) / horizontal


def mar(mouth_pts: np.ndarray) -> float:
    """mouth_pts: 4 точки [left, top, bottom, right] (срез mouth)."""
    left, top, bottom, right = mouth_pts
    horizontal = _dist(left, right)
    if horizontal == 0:
        return 0.0
    return _dist(top, bottom) / horizontal


class FatigueTracker:
    """Состояние по кадрам: калибровка, моргания, PERCLOS, микросон, зевота.
    Вызывать update(timestamp, ear_value, mar_value) на каждый кадр с лицом.
    Возвращает dict с метриками, списком events и полем status."""

    def __init__(self, cfg: dict):
        t = cfg["thresholds"]
        self.ear_closed = t["ear"]["closed"]          # порог (перезапишется калибровкой)
        self.mar_yawn = t["mar"]["yawn"]

        self.perclos_window_sec = t["perclos"]["window_sec"]
        self.perclos_yellow = t["perclos"]["yellow"]
        self.perclos_red = t["perclos"]["red"]

        self.blink_min_frames = t["blink"]["min_duration_frames"]
        self.microsleep_sec = t["blink"]["microsleep_sec"]
        self.yawn_min_duration = t["yawn"]["min_duration_sec"]

        a = cfg["alert"]
        self.yawns_per_window_yellow = a["yawns_per_window_yellow"]
        self.window_for_yawn_count_sec = a["window_for_yawn_count_sec"]

        self._calib = cfg.get("calibration", {"duration_sec": 10, "ear_ratio": 0.75})

        # скользящие окна
        self._eye_state_history = deque()   # (ts, is_closed) для PERCLOS
        self._yawn_history = deque()         # ts зевков

        # моргание / микросон
        self._eye_closed_since = None
        self._closed_frame_count = 0
        self.blink_count = 0
        self.microsleep_count = 0
        self._last_microsleep_active = False

        # зевок
        self._yawn_open_since = None
        self._yawn_active = False

        # калибровка
        self._calib_samples = []
        self._calib_until = None

        self.start_time = time.time()

    # ---------- калибровка ----------
    def start_calibration(self):
        self._calib_samples = []
        self._calib_until = time.time() + self._calib["duration_sec"]

    @property
    def calibrating(self) -> bool:
        return self._calib_until is not None and time.time() < self._calib_until

    def _finish_calibration(self):
        if self._calib_samples:
            neutral = float(np.median(self._calib_samples))
            self.ear_closed = neutral * self._calib["ear_ratio"]
        self._calib_until = None

    # ---------- основной апдейт ----------
    def update(self, timestamp: float, ear_value: float, mar_value: float) -> dict:
        # во время калибровки только копим EAR, событий не генерим
        if self.calibrating:
            self._calib_samples.append(ear_value)
            return {"timestamp": timestamp, "ear": ear_value, "mar": mar_value,
                    "eye_closed": False, "perclos": 0.0, "blink_count": self.blink_count,
                    "blink_rate_per_min": 0.0, "microsleep_active": False,
                    "microsleep_count": self.microsleep_count,
                    "yawn_active": False, "yawns_in_window": 0,
                    "ear_threshold": self.ear_closed, "calibrating": True,
                    "events": [], "status": "GREEN"}
        if self._calib_until is not None:
            self._finish_calibration()

        events: list[str] = []
        is_closed = ear_value < self.ear_closed

        # --- моргание / микросон ---
        if is_closed:
            if self._eye_closed_since is None:
                self._eye_closed_since = timestamp
                self._closed_frame_count = 0
            self._closed_frame_count += 1
            closed_duration = timestamp - self._eye_closed_since
            is_microsleep = closed_duration >= self.microsleep_sec
            if is_microsleep and not self._last_microsleep_active:
                self.microsleep_count += 1
            self._last_microsleep_active = is_microsleep
        else:
            if self._eye_closed_since is not None:
                closed_duration = timestamp - self._eye_closed_since
                if (self._closed_frame_count >= self.blink_min_frames
                        and closed_duration < self.microsleep_sec):
                    self.blink_count += 1
            self._eye_closed_since = None
            self._closed_frame_count = 0
            self._last_microsleep_active = False

        # --- PERCLOS ---
        # По методологии PERCLOS нормальные моргания НЕ считаются: учитываем
        # кадр как "закрытый" только если закрытие уже длится дольше моргания
        # (blink_max ~0.4 сек). Иначе шумные микро-нырки EAR раздувают PERCLOS.
        closed_long = (
            is_closed
            and self._eye_closed_since is not None
            and (timestamp - self._eye_closed_since) > 0.4
        )
        self._eye_state_history.append((timestamp, closed_long))
        cutoff = timestamp - self.perclos_window_sec
        while self._eye_state_history and self._eye_state_history[0][0] < cutoff:
            self._eye_state_history.popleft()
        closed_count = sum(1 for _, c in self._eye_state_history if c)
        perclos = closed_count / len(self._eye_state_history) if self._eye_state_history else 0.0

        # --- зевок ---
        if mar_value > self.mar_yawn:
            if self._yawn_open_since is None:
                self._yawn_open_since = timestamp
            elif (not self._yawn_active
                  and (timestamp - self._yawn_open_since) >= self.yawn_min_duration):
                self._yawn_active = True
                events.append("YAWN")
        else:
            if self._yawn_active:
                self._yawn_history.append(timestamp)
            self._yawn_open_since = None
            self._yawn_active = False

        yawn_cutoff = timestamp - self.window_for_yawn_count_sec
        while self._yawn_history and self._yawn_history[0] < yawn_cutoff:
            self._yawn_history.popleft()
        yawns_in_window = len(self._yawn_history)

        # --- blink rate ---
        window_span = (self._eye_state_history[-1][0] - self._eye_state_history[0][0]
                       if len(self._eye_state_history) > 1 else 0.0)
        blink_rate = (self.blink_count / window_span) * 60.0 if window_span > 0 else 0.0

        microsleep_now = self._last_microsleep_active

        # --- события и статус ---
        if microsleep_now:
            events.append("MICROSLEEP")
        if perclos >= self.perclos_red:
            events.append("DROWSY_RED")
        elif perclos >= self.perclos_yellow:
            events.append("DROWSY_YELLOW")
        if yawns_in_window >= self.yawns_per_window_yellow:
            events.append("YAWN_YELLOW")

        if microsleep_now or perclos >= self.perclos_red:
            status = "RED"
        elif perclos >= self.perclos_yellow or yawns_in_window >= self.yawns_per_window_yellow:
            status = "YELLOW"
        else:
            status = "GREEN"

        return {"timestamp": timestamp, "ear": ear_value, "mar": mar_value,
                "eye_closed": is_closed, "perclos": perclos,
                "blink_count": self.blink_count, "blink_rate_per_min": blink_rate,
                "microsleep_active": microsleep_now, "microsleep_count": self.microsleep_count,
                "yawn_active": self._yawn_active, "yawns_in_window": yawns_in_window,
                "ear_threshold": self.ear_closed, "calibrating": False,
                "events": events, "status": status}