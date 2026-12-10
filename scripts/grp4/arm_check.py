#!/usr/bin/env python
"""Live-Anzeige der Motorpositionen beider Arme (Rohwerte 0..4095), nur lesen.

Zum Pruefen: Bewegt sich beim Bewegen eines Arms die richtige Spalte? Kommen ueberhaupt Werte?
Vorher alle anderen LeRobot-Programme beenden (sie blockieren den Port).

    python arm_check.py            beide Arme
    python arm_check.py leader     nur den Leader
Beenden: Ctrl+C
"""

from __future__ import annotations

import sys
import time

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

PORTS = {"follower": "/dev/so101_follower", "leader": "/dev/so101_leader"}
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def make_bus(port: str) -> SerialMotorsBus:
    motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_M100_100) for i, n in enumerate(NAMES, 1)}
    return SerialMotorsBus(port=port, motors=motors)


def main() -> None:
    arms = [a for a in PORTS if len(sys.argv) < 2 or a in sys.argv[1:]]
    buses: dict[str, SerialMotorsBus] = {}
    for arm in arms:
        try:
            bus = make_bus(PORTS[arm])
            bus.connect()
            buses[arm] = bus
        except Exception as e:  # noqa: BLE001
            print(f"{arm}: FEHLER beim Verbinden ({PORTS[arm]}): {e}")
    if not buses:
        sys.exit(1)

    start = {a: b.sync_read("Present_Position", normalize=False, num_retry=3) for a, b in buses.items()}
    lines = len(NAMES) + 3
    print("\n" * lines, end="")
    try:
        while True:
            now = {}
            for arm, bus in buses.items():
                try:
                    now[arm] = bus.sync_read("Present_Position", normalize=False, num_retry=3)
                except Exception as e:  # noqa: BLE001
                    now[arm] = {n: f"ERR {type(e).__name__}" for n in NAMES}
            out = [f"{'MOTOR':<14}" + "".join(f"| {a:^24}" for a in buses), "-" * (14 + 26 * len(buses))]
            for n in NAMES:
                row = f"{n:<14}"
                for arm in buses:
                    v = now[arm][n]
                    if isinstance(v, int):
                        d = v - start[arm][n]
                        row += f"| {v:5d}  (bewegt {d:+5d})    "[:26]
                    else:
                        row += f"| {v:<24}"
                out.append(row)
            out.append("Arm bewegen -> 'bewegt' muss sich aendern.  Ctrl+C = Ende")
            print(f"\033[{lines}A" + "\n".join(f"{line:<70}" for line in out))
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        for bus in buses.values():
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
