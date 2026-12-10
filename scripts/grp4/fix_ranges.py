#!/usr/bin/env python
"""Bewegungsbereiche beider Arme neu aufnehmen (Nullstellungen bleiben unveraendert).

Wozu: LeRobot nimmt die MITTE des aufgezeichneten Bereichs als 0 Grad. Wurde ein Gelenk beim
Kalibrieren nicht ganz bis zu den Anschlaegen bewegt, sind Leader und Follower an diesem Gelenk
versetzt, oder der Leader befiehlt dem Follower Positionen ausserhalb seiner Grenzen
(-> Motor drueckt dagegen -> Ueberlast -> Motor schaltet ab).

    python fix_ranges.py                      alle Gelenke (ausser wrist_roll), beide Arme
    python fix_ranges.py shoulder_pan         nur dieses Gelenk
Ablauf: Starten -> bei BEIDEN Armen die Gelenke bis zu den Anschlaegen bewegen -> Enter.
Die Bereiche werden nur VERGROESSERT, nie verkleinert: Ein Gelenk, das ihr nicht oder nur
wenig bewegt, behaelt seinen alten Bereich. Die Motoren sind ohne Kraft (Follower festhalten!).
"""

from __future__ import annotations

import os
import select
import sys
import termios
import time

from lerobot.robots.so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader

ALL = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "gripper"]
MAX_SPAN = 3800  # mehr geht mechanisch nicht -> Wert ist ueber 0/4095 gesprungen


def enter_pressed() -> bool:
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    return bool(ready) and sys.stdin.readline() is not None


def main() -> None:
    motors = [m for m in sys.argv[1:] if m in ALL] or ALL
    devices = {
        "Follower": SOFollower(
            SOFollowerRobotConfig(
                port=os.environ.get("FOLLOWER_PORT", "/dev/so101_follower"),
                id=os.environ.get("FOLLOWER_ID", "grp4_follower"),
            )
        ),
        "Leader": SOLeader(
            SOLeaderTeleopConfig(
                port=os.environ.get("LEADER_PORT", "/dev/so101_leader"),
                id=os.environ.get("LEADER_ID", "grp4_leader"),
            )
        ),
    }
    for dev in devices.values():
        if not dev.calibration:
            sys.exit(f"{dev.id}: keine Kalibrierdatei - zuerst kalibrieren.")
        dev.bus.connect()
        dev.bus.disable_torque()  # loescht auch einen Ueberlast-Fehler

    read = {n: d.bus.sync_read("Present_Position", motors, normalize=False, num_retry=5) for n, d in devices.items()}
    # mit den bisherigen Bereichen starten -> Bereiche koennen nur wachsen
    mins = {n: {m: min(v[m], devices[n].calibration[m].range_min) for m in motors} for n, v in read.items()}
    maxs = {n: {m: max(v[m], devices[n].calibration[m].range_max) for m in motors} for n, v in read.items()}

    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except termios.error:
        pass
    print("\n>>> Bei BEIDEN Armen jedes Gelenk langsam bis zu BEIDEN Anschlaegen bewegen, dann Enter <<<")
    lines = 2 * len(motors) + 5
    print("\n" * lines, end="")
    tick, warning = 0, ""
    while True:
        tick += 1
        out = [f"Messung #{tick}", f"{'ARM':<9}{'GELENK':<15}|{'MIN':>6} |{'JETZT':>6} |{'MAX':>6} | BEREICH"]
        wrapped = []
        for name, dev in devices.items():
            pos = dev.bus.sync_read("Present_Position", motors, normalize=False, num_retry=5)
            for m in motors:
                mins[name][m] = min(mins[name][m], pos[m])
                maxs[name][m] = max(maxs[name][m], pos[m])
                span = maxs[name][m] - mins[name][m]
                old = dev.calibration[m]
                if span > MAX_SPAN:
                    mark = "UEBERLAUF!"
                    wrapped.append(f"{name} {m}")
                else:
                    gained = span - (old.range_max - old.range_min)
                    mark = f"+{gained} groesser" if gained > 0 else "unveraendert"
                out.append(f"{name:<9}{m:<15}|{mins[name][m]:>6} |{pos[m]:>6} |{maxs[name][m]:>6} | {span:5d} {mark}")
        if wrapped:
            out.append(f"FEHLER: {', '.join(wrapped)} ueber 0/4095 gesprungen -> Ctrl+C, calibrate_arm.py verwenden")
        else:
            out.append("Fertig? Enter = speichern,  Ctrl+C = abbrechen ohne Speichern")
        out.append(warning)
        print(f"\033[{lines}A" + "\n".join(f"{line:<90}" for line in out), flush=True)
        if enter_pressed():
            if not wrapped:
                break
            warning = "Enter ignoriert - Ueberlauf."
        time.sleep(0.03)

    print("\nNeue Bereiche:")
    for name, dev in devices.items():
        for m in motors:
            c = dev.calibration[m]
            print(f"  {name:<9}{m:<15} {c.range_min:5d}-{c.range_max:<5d} -> {mins[name][m]:5d}-{maxs[name][m]:<5d}")
            c.range_min, c.range_max = mins[name][m], maxs[name][m]
        dev.bus.write_calibration(dev.calibration)
        dev._save_calibration()
    ok = all(dev.bus.is_calibrated for dev in devices.values())
    print("Gespeichert." if ok else "WARNUNG: Kalibrierung passt nicht zu den Motoren!")
    for dev in devices.values():
        dev.bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
