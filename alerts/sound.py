"""Звуковые тревоги. На Windows — winsound (встроенный, ноль зависимостей).
Звук в отдельном потоке, чтобы не блокировать видеоцикл.
YELLOW — короткий бип, RED — сирена (повторяется, пока статус RED)."""
import sys
import threading
import time


class AlertSound:
    def __init__(self):
        self._status = "GREEN"
        self._running = True
        self._is_windows = sys.platform == "win32"
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_status(self, status: str):
        """Вызывать из основного цикла каждый кадр. Дёшево."""
        self._status = status

    def _beep(self, freq: int, dur_ms: int):
        if self._is_windows:
            import winsound
            winsound.Beep(freq, dur_ms)
        else:
            # fallback: терминальный bell
            print("\a", end="", flush=True)
            time.sleep(dur_ms / 1000)

    def _loop(self):
        yellow_last = 0.0
        while self._running:
            s = self._status
            if s == "RED":
                # сирена: два тона подряд, крутится пока RED
                self._beep(880, 250)
                self._beep(660, 250)
            elif s == "YELLOW":
                # одиночный бип раз в 3 секунды
                if time.time() - yellow_last > 3.0:
                    self._beep(523, 200)
                    yellow_last = time.time()
                time.sleep(0.1)
            else:
                time.sleep(0.1)

    def stop(self):
        self._running = False
