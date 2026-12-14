#!/usr/bin/env python
"""Video der Uebersichtskamera von jedem Modell-Lauf (fuer die Praesentation).

rollout_smooth.py haengt das in lerobot-rollout ein, wenn $VIDEO_LOG (Ziel-Datei .mp4) gesetzt ist. Es liest
nur das letzte Bild der schon geoeffneten Kamera mit, der Roboter wartet nie darauf. Gespeichert wird in
Echtzeit als H.264 (laeuft in PowerPoint, Browser, VLC). Geht etwas schief, laeuft der Roboter normal weiter.

tower.py/sort.py legen die Videos nach results/videos/<modell>_<zeit>/run01_step01_<aufgabe>_<ergebnis>.mp4.
"""

from __future__ import annotations

import subprocess
import threading
import time

FPS = 30


class VideoLog:
    def __init__(self, camera, path: str) -> None:  # type: ignore[no-untyped-def]
        self.camera, self.path = camera, path
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="video_log", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        proc = None
        try:
            n, t0 = 0, 0.0
            while not self.stop_event.is_set():
                frame = self.camera.latest_frame
                if frame is None:
                    time.sleep(0.02)
                    continue
                if proc is None:
                    h, w = frame.shape[:2]
                    proc = subprocess.Popen(
                        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                         "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.path],
                        stdin=subprocess.PIPE, start_new_session=True,  # Strg+C trifft ffmpeg nicht
                    )
                    t0 = time.monotonic()
                assert proc.stdin is not None
                proc.stdin.write(frame.tobytes())
                n += 1
                # fester Takt; haengt das Schreiben hinterher, werden Bilder wiederholt (Laenge bleibt echt)
                self.stop_event.wait(max(0.0, t0 + n / FPS - time.monotonic()))
        except Exception as e:  # noqa: BLE001
            print(f"[Video] WARNUNG: Aufnahme abgebrochen ({e})")
        finally:
            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.close()
                    proc.wait(timeout=20)
                    print(f"[Video] gespeichert: {self.path}")
                except Exception as e:  # noqa: BLE001
                    print(f"[Video] WARNUNG: {e}")

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=25)


def install(path: str | None, cls=None, cam: str = "top") -> None:  # type: ignore[no-untyped-def]
    if not path:
        return
    if cls is None:
        from lerobot.robots.so_follower.so_follower import SOFollower as cls  # noqa: N813
    orig_connect, orig_disconnect = cls.connect, cls.disconnect
    state: dict[str, VideoLog] = {}

    def connect(self, *a, **k):  # type: ignore[no-untyped-def]
        out = orig_connect(self, *a, **k)
        if cam in self.cameras and "log" not in state:
            state["log"] = VideoLog(self.cameras[cam], path)
        return out

    def disconnect(self, *a, **k):  # type: ignore[no-untyped-def]
        try:
            return orig_disconnect(self, *a, **k)
        finally:
            if "log" in state:
                state.pop("log").stop()

    cls.connect, cls.disconnect = connect, disconnect
