#!/usr/bin/env python
"""Greif-Kontrolle ueber den Greiferwinkel (ohne Kamera).

Erkennt waehrend eines autonomen Schritts, ob der Greifer einen Klotz haelt oder leer zugegriffen hat.
Grundlage sind die Motor-Logs der Aufnahmen (results/monitor/record_*.csv), Greifer 0 = zu.
Waehrend ein Klotz gehalten wird (Last >= 15) gilt dort: Ist 14-21, Soll 0-12, Ist - Soll 3-19.

    Klotz gegriffen   Ist bleibt >= HOLD_MIN stehen, obwohl Soll mind. GAP tiefer liegt (Klotz blockiert)
    leer zugegriffen  Soll < CLOSED und Ist < EMPTY (Greifer ganz zu)

Ein Griff zaehlt erst nach einem Oeffnen (Soll > OPEN) und wenn der Zustand HOLD_S Sekunden anhaelt.
Nach dem ersten erfolgreichen Griff wird nichts mehr gezaehlt (Ablegen / Zurueckfahren schliesst den
Greifer ebenfalls leer).

rollout_smooth.py installiert die Kontrolle und schreibt am Ende das Ergebnis nach $GRIP_REPORT (JSON);
tower.py liest es nach jedem Schritt und protokolliert es in results/<aufgabe>_grip.csv.
Schwellen anpassbar per Umgebungsvariable GRIP_OPEN / GRIP_CLOSED / GRIP_GAP / GRIP_HOLD_MIN / GRIP_EMPTY.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

OPEN = float(os.environ.get("GRIP_OPEN", "20"))
CLOSED = float(os.environ.get("GRIP_CLOSED", "8"))
GAP = float(os.environ.get("GRIP_GAP", "4"))
HOLD_MIN = float(os.environ.get("GRIP_HOLD_MIN", "12"))
EMPTY = float(os.environ.get("GRIP_EMPTY", "6"))
HOLD_S = 0.3


class GripWatch:
    def __init__(self) -> None:
        self.goal: float | None = None
        self.pos: float | None = None
        self.opened = False
        self.state: str | None = None  # "hold" / "empty" / None
        self.since = 0.0
        self.grasped = False
        self.misses = 0

    def update(self, goal: float | None = None, pos: float | None = None, now: float | None = None) -> None:
        if goal is not None:
            self.goal = goal
        if pos is not None:
            self.pos = pos
        if self.goal is None or self.pos is None or self.grasped:
            return
        now = time.monotonic() if now is None else now
        if self.goal > OPEN:
            self.opened, self.state = True, None
            return
        if not self.opened:
            return
        if self.pos >= HOLD_MIN and self.pos - self.goal >= GAP:
            state = "hold"
        elif self.goal < CLOSED and self.pos < EMPTY:
            state = "empty"
        else:
            state = None
        if state != self.state:
            self.state, self.since = state, now
            return
        if state is None or now - self.since < HOLD_S:
            return
        if state == "hold":
            self.grasped = True
            print(f"[Greifer] Klotz gegriffen (Ist {self.pos:.1f}, Soll {self.goal:.1f})")
        else:
            self.misses += 1
            self.opened, self.state = False, None
            print(f"[Greifer] LEER zugegriffen (Ist {self.pos:.1f}) - Fehlgriff {self.misses}")

    def report(self) -> dict:
        return {"grasped": self.grasped, "misses": self.misses}


def install(report_path: str | None) -> GripWatch:
    """In lerobot-rollout einhaengen: Soll-Werte aus send_action, Ist-Werte aus get_observation."""
    import atexit

    from lerobot.robots.so_follower.so_follower import SOFollower

    watch = GripWatch()
    orig_send, orig_obs = SOFollower.send_action, SOFollower.get_observation

    def send_action(self, action):  # type: ignore[no-untyped-def]
        if "gripper.pos" in action:
            watch.update(goal=float(action["gripper.pos"]))
        return orig_send(self, action)

    def get_observation(self):  # type: ignore[no-untyped-def]
        obs = orig_obs(self)
        if "gripper.pos" in obs:
            watch.update(pos=float(obs["gripper.pos"]))
        return obs

    SOFollower.send_action = send_action  # type: ignore[method-assign]
    SOFollower.get_observation = get_observation  # type: ignore[method-assign]
    if report_path:
        atexit.register(lambda: Path(report_path).write_text(json.dumps(watch.report())))
    return watch


def read_report(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None
