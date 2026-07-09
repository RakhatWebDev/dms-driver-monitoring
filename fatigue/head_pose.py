"""Head pose через solvePnP + временная логика.
Углы: yaw (поворот влево/вправо), pitch (вверх/вниз), roll (наклон вбок).
События: GAZE_OFF (взгляд не на дороге дольше N сек), HEAD_NOD (голова упала вниз).
"""
import time

import cv2
import numpy as np

from fatigue.face_mesh import POSE_3D_MODEL


def head_pose_angles(pose_2d: np.ndarray, frame_w: int, frame_h: int):
    """pose_2d: 6 точек из FaceMesh.process()['pose_2d'].
    Возвращает (yaw, pitch, roll) в градусах или None, если solvePnP не сошёлся."""
    focal = frame_w  # приближение: фокусное ~ ширине кадра
    cam_matrix = np.array([
        [focal, 0, frame_w / 2],
        [0, focal, frame_h / 2],
        [0, 0, 1],
    ], dtype=np.float64)
    dist = np.zeros((4, 1))

    ok, rvec, _ = cv2.solvePnP(POSE_3D_MODEL, pose_2d, cam_matrix, dist,
                               flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    # углы Эйлера из матрицы поворота
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))          # вверх/вниз
        yaw = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))     # влево/вправо
        roll = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))    # наклон вбок
    else:
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        yaw = 0.0
        roll = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))
    return float(yaw), float(pitch), float(roll)


class HeadPoseTracker:
    """Временная логика поверх мгновенных углов: события только если
    голова отвёрнута/опущена дольше порога — одиночные повороты не триггерят."""

    def __init__(self, cfg: dict):
        self.yaw_max = cfg["head_pose"]["yaw_max_deg"]
        self.pitch_min = cfg["head_pose"]["pitch_min_deg"]
        self.hold_sec = cfg["head_pose"]["gaze_off_sec"]
        self._off_since: float | None = None
        self._down_since: float | None = None
        # сглаживание углов (EMA), сырые значения solvePnP дрожат
        self._ema: np.ndarray | None = None
        self._alpha = 0.4

    def update(self, angles, ts: float | None = None) -> dict:
        """angles: (yaw, pitch, roll) или None (лица нет / PnP не сошёлся)."""
        ts = ts if ts is not None else time.time()
        events: list[str] = []

        if angles is None:
            # лицо потеряно — считаем как «взгляд не на дороге»
            if self._off_since is None:
                self._off_since = ts
            elif ts - self._off_since >= self.hold_sec:
                events.append("GAZE_OFF")
            return {"events": events, "yaw": None, "pitch": None, "roll": None}

        raw = np.array(angles)
        self._ema = raw if self._ema is None else self._alpha * raw + (1 - self._alpha) * self._ema
        yaw, pitch, roll = self._ema

        # взгляд в сторону
        if abs(yaw) > self.yaw_max:
            if self._off_since is None:
                self._off_since = ts
            elif ts - self._off_since >= self.hold_sec:
                events.append("GAZE_OFF")
        else:
            self._off_since = None

        # голова опущена (кивание при засыпании)
        if pitch < self.pitch_min:
            if self._down_since is None:
                self._down_since = ts
            elif ts - self._down_since >= self.hold_sec:
                events.append("HEAD_NOD")
        else:
            self._down_since = None

        return {"events": events,
                "yaw": float(yaw), "pitch": float(pitch), "roll": float(roll)}
