"""DMS — шаг 3: усталость + head pose + нарушения (YOLO-World) + звук.
Камера -> Face Mesh + YOLO-World -> статус GREEN/YELLOW/RED + сирена.

Запуск:  python main.py            — обычный запуск (журнал копится)
         python main.py --fresh    — стереть журнал и снапшоты (чистое демо)
Клавиши: c — калибровка (10 сек, нейтральное лицо), q — выход.
"""
import os
os.environ["GLOG_minloglevel"] = "3"   # глушим служебный спам mediapipe

import argparse
import shutil
import time

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from alerts.sound import AlertSound
from capture import FrameGrabber
from fatigue.face_mesh import FaceMesh
from fatigue.head_pose import HeadPoseTracker, head_pose_angles
from fatigue.metrics import FatigueTracker, ear, mar
from violations.detector import ViolationDetector
from violations.seatbelt import SeatbeltDetector
from storage.logger import EventLogger
from translations import EVENT_RU, STATUS_RU

COLORS = {"GREEN": (0, 200, 0), "YELLOW": (0, 220, 220), "RED": (0, 0, 255)}
RANK = {"GREEN": 0, "YELLOW": 1, "RED": 2}

POSE_RED = {"HEAD_NOD"}
POSE_YELLOW = {"GAZE_OFF"}
VIOLATION_RED = {"PHONE", "CIGARETTE"}     # нарушение = сразу RED
VIOLATION_YELLOW = {"NO_SEATBELT"}

_RU_FONT_PATHS = (
    "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
)
_ru_font_cache: dict[int, ImageFont.FreeTypeFont] = {}


def _ru_font(size: int) -> ImageFont.FreeTypeFont:
    """cv2.putText не рисует кириллицу — берём TrueType-шрифт с поддержкой RU."""
    if size not in _ru_font_cache:
        for path in _RU_FONT_PATHS:
            if os.path.exists(path):
                _ru_font_cache[size] = ImageFont.truetype(path, size)
                break
        else:
            _ru_font_cache[size] = ImageFont.load_default()
    return _ru_font_cache[size]


def draw_ru_texts(frame: np.ndarray, items: list[tuple[str, tuple[int, int], int, tuple[int, int, int]]]):
    """Рисует список русских надписей поверх кадра за один проход через PIL.
    org — левый нижний угол текста (как у cv2.putText), color — BGR."""
    if not items:
        return
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    for text, (x, y), size, color in items:
        draw.text((x, y - size), text, font=_ru_font(size), fill=(color[2], color[1], color[0]))
    frame[:, :, :] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def worst(*statuses: str) -> str:
    return max(statuses, key=lambda s: RANK[s])


def main():
    parser = argparse.ArgumentParser(description="Driver Monitoring System")
    parser.add_argument("--fresh", action="store_true",
                        help="стереть журнал (events.db) и снапшоты перед стартом")
    args = parser.parse_args()

    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.fresh:
        s = cfg.get("storage", {})
        db = s.get("db_path", "events.db")
        snaps = s.get("snapshot_dir", "snapshots")
        if os.path.exists(db):
            os.remove(db)
        shutil.rmtree(snaps, ignore_errors=True)
        print("[i] --fresh: журнал и снапшоты очищены")

    cam = FrameGrabber(cfg["camera"]).start()
    mesh = FaceMesh()
    tracker = FatigueTracker(cfg)
    pose_tracker = HeadPoseTracker(cfg)
    detector = ViolationDetector(cfg)
    seatbelt = SeatbeltDetector(cfg)
    logger = EventLogger(cfg)
    sound = AlertSound()

    status, red_until = "GREEN", 0.0
    fps_t, fps_n, fps = time.time(), 0, 0.0
    last_ts = -1.0

    # окно: ASCII-имя (не-ASCII в HighGUI на Windows создаёт окна-дубли!)
    WIN = "DMS - Driver Camera"
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    demo = cfg.get("demo", {})
    cv2.moveWindow(WIN, demo.get("window_x", 20), demo.get("window_y", 60))

    session_started = False   # сессия стартует после первой калибровки
    calib_requested = False

    print("[i] c — калибровка, q — выход")
    try:
        while True:
            item = cam.read()
            if item is None:
                time.sleep(0.005)
                continue
            ts, frame = item
            if ts == last_ts:
                # камера ещё не дала новый кадр — не обрабатываем тот же дважды
                # (иначе: двойной текст оверлея, грязные снапшоты, дутый blink rate)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
                time.sleep(0.002)
                continue
            last_ts = ts
            clean_frame = frame.copy()   # чистый кадр для снапшотов-доказательств
            h, w = frame.shape[:2]
            ru_texts: list[tuple[str, tuple[int, int], int, tuple[int, int, int]]] = []
            all_events: list[str] = []
            fatigue_status, pose_events = "GREEN", []
            mouth_pts = None

            lms = mesh.process(frame)
            if lms is not None:
                mouth_pts = lms["mouth"]
                e = (ear(lms["left_eye"]) + ear(lms["right_eye"])) / 2.0
                m = mar(lms["mouth"])
                res = tracker.update(ts, e, m)
                fatigue_status = res["status"]
                all_events += res["events"]

                angles = head_pose_angles(lms["pose_2d"], w, h)
                pres = pose_tracker.update(angles, ts)
                pose_events = pres["events"]
                all_events += pose_events

                for p in np.vstack([lms["left_eye"], lms["right_eye"], lms["mouth"]]):
                    cv2.circle(frame, tuple(p.astype(int)), 1, (255, 200, 0), -1)
                cv2.putText(frame,
                            f"EAR {res['ear']:.3f}/{res['ear_threshold']:.3f}  "
                            f"MAR {res['mar']:.2f}  PERCLOS {res['perclos']:.2f}  "
                            f"blink/min {res['blink_rate_per_min']:.0f}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                if pres["yaw"] is not None:
                    cv2.putText(frame,
                                f"yaw {pres['yaw']:+.0f}  pitch {pres['pitch']:+.0f}  "
                                f"yawns {res['yawns_in_window']}  micro {res['microsleep_count']}",
                                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                if res["calibrating"]:
                    ru_texts.append(("КАЛИБРОВКА... смотрите прямо", (10, 80), 22, (0, 220, 220)))
                elif calib_requested and not session_started:
                    session_started = True
                    print("[i] Калибровка завершена — смена начата")
            else:
                pres = pose_tracker.update(None, ts)
                pose_events = pres["events"]
                all_events += pose_events
                ru_texts.append(("ЛИЦО НЕ НАЙДЕНО", (10, 55), 24, (0, 0, 255)))

            # --- нарушения (YOLO-World) ---
            vres = detector.update(frame, ts, mouth_pts)
            all_events += vres["events"]
            for evt, xyxy, conf in vres["detections"]:
                x1, y1, x2, y2 = map(int, xyxy)
                if evt == "SEATBELT_OK":
                    col = (0, 200, 0)          # ремень найден — зелёный, это ОК
                elif evt in VIOLATION_RED:
                    col = (0, 0, 255)          # телефон/сигарета — красный
                else:
                    col = (0, 220, 220)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                label = EVENT_RU.get(evt, evt)
                ru_texts.append((f"{label} {conf:.2f}", (x1, y1 - 5), 16, col))

            # --- ремень (геометрия) ---
            face_all = lms["all"] if lms is not None else None
            sres = seatbelt.update(frame, ts, face_all)
            all_events += sres["events"]
            if sres["line"] is not None:
                lx1, ly1, lx2, ly2 = sres["line"]
                cv2.line(frame, (lx1, ly1), (lx2, ly2), (0, 200, 0), 3)
                ru_texts.append(("РЕМЕНЬ ПРИСТЁГНУТ", (lx1, ly1 - 8), 16, (0, 200, 0)))

            # --- сводный статус ---
            status = fatigue_status
            if POSE_RED & set(pose_events) or VIOLATION_RED & set(vres["events"]):
                status = "RED"
            elif POSE_YELLOW & set(pose_events) or VIOLATION_YELLOW & set(vres["events"]):
                status = worst(status, "YELLOW")

            now = time.time()
            if status == "RED":
                red_until = now + 3.0
            elif now < red_until:
                status = "RED"

            for i, ev in enumerate(dict.fromkeys(all_events)):
                ru_texts.append((EVENT_RU.get(ev, ev), (10, 115 + 30 * i), 22, (0, 0, 255)))

            # --- до старта сессии: режим ожидания ---
            if not session_started:
                status = "GREEN"
                if not (lms is not None and res["calibrating"]):
                    ru_texts.append(("Нажмите C — калибровка и старт смены",
                                     (10, h - 40), 24, (0, 220, 220)))
            else:
                # --- журнал событий (чистый кадр как доказательство) ---
                if all_events:
                    logger.log(all_events, clean_frame, ts)
                # метрики для живого графика (раз в ~1 сек, только при наличии лица)
                if lms is not None:
                    logger.log_metrics(res["perclos"], res["ear"],
                                       res["blink_rate_per_min"], status, ts)

            sound.set_status(status if session_started else "GREEN")
            cv2.rectangle(frame, (w - 190, 10), (w - 10, 50), COLORS[status], -1)
            ru_texts.append((STATUS_RU[status], (w - 180, 38), 20, (0, 0, 0)))

            fps_n += 1
            if time.time() - fps_t >= 1.0:
                fps, fps_n, fps_t = fps_n, 0, time.time()
            cv2.putText(frame, f"{fps:.0f} FPS", (10, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            draw_ru_texts(frame, ru_texts)
            cv2.imshow(WIN, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                calib_requested = True
                tracker.start_calibration()
    finally:
        sound.stop()
        cam.stop()
        mesh.close()
        cv2.destroyAllWindows()
        print("\n=== Сводка событий за сессию ===")
        for typ, cnt in logger.summary():
            print(f"  {typ}: {cnt}")
        logger.close()


if __name__ == "__main__":
    main()