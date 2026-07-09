Команда: TechnoForce
# DMS — Driver Monitoring System

Интеллектуальная система контроля усталости, микросна и нарушений водителя.
Хакатон-прототип: real-time CV на обычной webcam.

## Что детектирует

| Категория | События | Метод |
|-----------|---------|-------|
| Усталость | микросон, PERCLOS, зевота, частота морганий | MediaPipe FaceLandmarker (478 точек), EAR/MAR |
| Голова | взгляд не на дороге, кивание | solvePnP head pose (yaw/pitch/roll) |
| Нарушения | телефон, сигарета | YOLO-World (zero-shot, без обучения) |
| Ремень | не пристёгнут | Классический CV: Canny + HoughLinesP (диагональная лямка) |

Все события пишутся в SQLite с фото-снапшотами. Дашборд диспетчера — Streamlit.

## Установка

```powershell
py -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Модели (face_landmarker.task, yolov8s-worldv2.pt) скачиваются автоматически
при первом запуске.

## Запуск

Терминал 1 — камера и детекция:
```powershell
python main.py            # обычный запуск
python main.py --fresh    # очистить журнал перед демо
```

Терминал 2 — дашборд диспетчера (опционально):
```powershell
streamlit run dashboard/app.py
```

## Горячие клавиши

- `c` — калибровка порога EAR под водителя (10 сек, нейтральное лицо). Делать при каждой смене водителя/освещения.
- `q` — выход (в консоли печатается сводка событий).

## Все пороги — в config.yaml

Ключевые ручки при тюнинге:
- `calibration.ear_ratio` (0.75) — ниже = меньше ложных микроснов, но позже детекция
- `head_pose.pitch_min_deg` (-20) — сдвинуть, если камера смотрит снизу и pitch смещён
- `violations.conf` (0.35) — порог уверенности YOLO
- `seatbelt.enabled` — выключить проверку ремня целиком

## Структура

```
main.py               # entry point: цикл камера -> детекция -> статус -> журнал
capture.py            # поток захвата кадров (FrameGrabber)
config.yaml           # ВСЕ пороги
fatigue/
  face_mesh.py        # MediaPipe Tasks API wrapper (FaceLandmarker)
  metrics.py          # EAR, MAR, PERCLOS, моргания, микросон, зевота, калибровка
  head_pose.py        # solvePnP + GAZE_OFF / HEAD_NOD
violations/
  detector.py         # YOLO-World: телефон, сигарета (+ привязка сигареты ко рту)
  seatbelt.py         # ремень через геометрию (Canny + HoughLinesP)
alerts/sound.py       # бип/сирена (winsound, отдельный поток)
storage/logger.py     # SQLite: события + снапшоты + метрики для графика
dashboard/app.py      # Streamlit-панель диспетчера
```

## Известные особенности

- Спам `Failed to send to clearcut` в консоли — телеметрия MediaPipe, безвредно.
- PERCLOS «остывает» до минуты после теста с закрытыми глазами — это окно 60 сек, не баг.
- Калибровка (`c`) обязательна при смене водителя, освещения или расстояния до камеры.
