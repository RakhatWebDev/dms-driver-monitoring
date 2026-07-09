"""Журнал событий: SQLite + снапшоты кадров-доказательств.
Каждое событие (MICROSLEEP, PHONE, CIGARETTE, ...) пишется с timestamp,
severity и путём к jpg-кадру. Дебаунс: одно и то же событие не спамит
чаще чем раз в cooldown секунд.
"""
import os
import sqlite3
import time
from datetime import datetime

import cv2


class EventLogger:
    def __init__(self, cfg: dict):
        s = cfg.get("storage", {})
        self.db_path = s.get("db_path", "events.db")
        self.snap_dir = s.get("snapshot_dir", "snapshots")
        self.cooldown = s.get("cooldown_sec", 10.0)
        # отдельные cooldown для "состояний" (не разовых событий):
        # ремень не пристёгнут — это состояние, пишем раз в минуту, не спамим
        self.cooldown_overrides = s.get("cooldown_overrides", {"NO_SEATBELT": 60.0})
        self.save_snapshots = s.get("save_snapshots", True)

        os.makedirs(self.snap_dir, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT,
                type TEXT,
                severity TEXT,
                snapshot TEXT
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT,
                perclos REAL,
                ear REAL,
                blink_rate REAL,
                status TEXT
            )
        """)
        self._conn.commit()
        self._last_logged: dict[str, float] = {}
        self._last_metric_ts = 0.0

    # severity по типу события
    _SEVERITY = {
        "MICROSLEEP": "RED", "HEAD_NOD": "RED", "DROWSY_RED": "RED",
        "PHONE": "RED", "CIGARETTE": "RED",
        "DROWSY_YELLOW": "YELLOW", "YAWN_YELLOW": "YELLOW",
        "GAZE_OFF": "YELLOW", "NO_SEATBELT": "YELLOW", "YAWN": "YELLOW",
    }

    def log(self, events: list[str], frame, ts: float | None = None):
        """Пишет новые события с дебаунсом. Возвращает список реально записанных."""
        ts = ts if ts is not None else time.time()
        written = []
        for evt in events:
            cd = self.cooldown_overrides.get(evt, self.cooldown)
            last = self._last_logged.get(evt, 0.0)
            if ts - last < cd:
                continue
            self._last_logged[evt] = ts

            snap_path = ""
            if self.save_snapshots and frame is not None:
                fname = f"{evt}_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
                snap_path = os.path.join(self.snap_dir, fname)
                cv2.imwrite(snap_path, frame)

            severity = self._SEVERITY.get(evt, "YELLOW")
            self._conn.execute(
                "INSERT INTO events (ts, type, severity, snapshot) VALUES (?,?,?,?)",
                (datetime.now().isoformat(timespec="seconds"), evt, severity, snap_path),
            )
            self._conn.commit()
            written.append(evt)
        return written

    def log_metrics(self, perclos, ear, blink_rate, status, ts=None):
        """Пишет метрики раз в ~1 сек (для живого графика на дашборде)."""
        ts = ts if ts is not None else time.time()
        if ts - self._last_metric_ts < 1.0:
            return
        self._last_metric_ts = ts
        self._conn.execute(
            "INSERT INTO metrics (ts, perclos, ear, blink_rate, status) VALUES (?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"),
             float(perclos), float(ear), float(blink_rate), status),
        )
        self._conn.commit()

    def recent_metrics(self, limit: int = 120):
        cur = self._conn.execute(
            "SELECT ts, perclos, ear, blink_rate, status FROM metrics ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return list(reversed(cur.fetchall()))

    def recent(self, limit: int = 20):
        """Последние события для дашборда/ленты."""
        cur = self._conn.execute(
            "SELECT ts, type, severity, snapshot FROM events ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return cur.fetchall()

    def summary(self):
        """Сводка по типам — для финального 'отчёта диспетчеру'."""
        cur = self._conn.execute(
            "SELECT type, COUNT(*) FROM events GROUP BY type ORDER BY COUNT(*) DESC"
        )
        return cur.fetchall()

    def close(self):
        self._conn.close()
