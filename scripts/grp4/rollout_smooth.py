#!/usr/bin/env python
"""lerobot-rollout mit Glaettung der Modell-Befehle (wird von tower.py/sort.py statt `lerobot-rollout`
aufgerufen, gleiche Argumente).

Gegen Zittern: Jeder Gelenk-Befehl des Modells wird mit einem Tiefpass (exponentieller gleitender
Mittelwert) geglaettet, bevor er an den Follower geht:

    befehl = alpha * modell + (1 - alpha) * letzter_befehl

SMOOTH_ALPHA (Umgebungsvariable): 1.0 = aus, 0.35 = Standard (bei 30 Hz ~0.1 s Verzoegerung),
kleiner = ruhiger, aber traeger. Der Greifer wird schwaecher geglaettet, damit er schnell zugreift.

Ausserdem Greif-Kontrolle (grip_check.py): Ergebnis nach $GRIP_REPORT,
und Video der Uebersichtskamera (video_log.py) nach $VIDEO_LOG.
"""

from __future__ import annotations

import os
import sys


def install_smoothing(alpha: float, gripper_alpha: float) -> None:
    from lerobot.robots.so_follower.so_follower import SOFollower

    orig_send = SOFollower.send_action
    state: dict[str, float] = {}

    def send_action(self, action):  # type: ignore[no-untyped-def]
        out = dict(action)
        for key, val in action.items():
            if not key.endswith(".pos"):
                continue
            a = gripper_alpha if key.startswith("gripper") else alpha
            prev = state.get(key)
            new = float(val) if prev is None else a * float(val) + (1 - a) * prev
            state[key] = new
            out[key] = new
        return orig_send(self, out)

    SOFollower.send_action = send_action  # type: ignore[method-assign]
    print(f"[Glaettung] alpha={alpha} (Greifer {gripper_alpha})")


def main() -> None:
    import grip_check

    grip_check.install(os.environ.get("GRIP_REPORT"))  # zuerst, damit sie die geglaetteten Befehle sieht
    import video_log

    video_log.install(os.environ.get("VIDEO_LOG"))
    alpha = float(os.environ.get("SMOOTH_ALPHA", "0.35"))
    if alpha < 1.0:
        install_smoothing(alpha, min(1.0, alpha * 2))
    from lerobot.scripts.lerobot_rollout import main as rollout_main

    sys.argv = ["lerobot-rollout"] + sys.argv[1:]
    rollout_main()


if __name__ == "__main__":
    main()
