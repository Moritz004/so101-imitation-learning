#!/usr/bin/env python
"""Teleoperation (ohne Kameras) mit Live-Ueberwachung der Follower-Motoren.

Zeigt pro Gelenk die Last in Prozent, Spannung und Fehlerstatus. Faellt ein Motor aus (Kraft weg,
Ueberlast, Strom, Spannung ...), wird sofort angezeigt WELCHES Gelenk in WELCHER Stellung.
Alles wird zusaetzlich in results/monitor_log.csv gespeichert.

    python teleop_monitor.py          Ctrl+C beendet
"""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path

from lerobot.robots.so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader

HERE = Path(__file__).resolve().parent
FPS = 30
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SHORT = {"shoulder_pan": "pan", "shoulder_lift": "lift", "elbow_flex": "elbow", "wrist_flex": "wrist",
         "wrist_roll": "roll", "gripper": "grip"}
STATUS_BITS = {1: "Spannung", 2: "Sensor", 4: "Temperatur", 8: "Strom", 16: "Winkel", 32: "Ueberlast"}


def status_text(v: int) -> str:
    return ", ".join(name for bit, name in STATUS_BITS.items() if v & bit) or str(v)


def load_pct(raw: int) -> float:
    """Feetech Present_Load: Bit 10 = Richtung, Rest = 0.1 %."""
    mag = (raw & 0x3FF) / 10
    return -mag if raw & 0x400 else mag


def main() -> None:
    robot = SOFollower(SOFollowerRobotConfig(
        port=os.environ.get("FOLLOWER_PORT", "/dev/so101_follower"),
        id=os.environ.get("FOLLOWER_ID", "grp4_follower")))
    leader = SOLeader(SOLeaderTeleopConfig(
        port=os.environ.get("LEADER_PORT", "/dev/so101_leader"),
        id=os.environ.get("LEADER_ID", "grp4_leader")))
    robot.connect(calibrate=False)
    leader.connect(calibrate=False)
    bus = robot.bus

    log_path = HERE / "results" / "monitor_log.csv"
    log_path.parent.mkdir(exist_ok=True)
    f = log_path.open("w", newline="")
    log = csv.writer(f)
    log.writerow(["t"] + [f"{j}_{k}" for j in JOINTS for k in ("ziel", "ist", "last", "status", "kraft")] + ["volt"])

    print("Teleoperation laeuft - Leader langsam bewegen. Ctrl+C = Ende.\n")
    print("Last in % (ab 60 % mit !, Motor schaltet bei Ueberlast ab):")
    t0 = time.time()
    peak = dict.fromkeys(JOINTS, 0.0)
    alarmed: set[str] = set()
    n = 0
    try:
        while True:
            start = time.perf_counter()
            action = leader.get_action()
            robot.send_action(action)
            n += 1
            if n % 3 == 0:  # Diagnose 10x pro Sekunde
                rd = lambda reg, norm=False: bus.sync_read(reg, normalize=norm, num_retry=2)  # noqa: E731
                try:
                    pos = rd("Present_Position", True)
                    load = {j: load_pct(v) for j, v in rd("Present_Load").items()}
                    st = rd("Status")
                    tq = rd("Torque_Enable")
                    volt = min(rd("Present_Voltage").values()) / 10
                except Exception as e:  # noqa: BLE001
                    print(f"\n!!! Lesefehler am Bus: {e}  (Kabel / Stromversorgung?)")
                    continue
                for j in JOINTS:
                    peak[j] = max(peak[j], abs(load[j]))
                goal = {j: action[f"{j}.pos"] for j in JOINTS}
                log.writerow([f"{time.time() - t0:.2f}"]
                             + [x for j in JOINTS for x in (f"{goal[j]:.1f}", f"{pos[j]:.1f}", f"{load[j]:.1f}", st[j], tq[j])]
                             + [volt])
                line = "  ".join(f"{SHORT[j]}:{load[j]:+5.0f}{'!' if abs(load[j]) >= 60 else ' '}" for j in JOINTS)
                print(f"\r{line}  {volt:4.1f}V ", end="", flush=True)

                bad = [j for j in JOINTS if st[j] or not tq[j]]
                for j in bad:
                    if j in alarmed:
                        continue
                    alarmed.add(j)
                    why = status_text(st[j]) if st[j] else "Kraft aus"
                    print(f"\n\n!!!!! {j} AUSGEFALLEN: {why}")
                    print(f"      Stellung (Ziel / ist): " + ", ".join(
                        f"{SHORT[k]} {goal[k]:.0f}/{pos[k]:.0f}" for k in JOINTS))
                    print(f"      Last kurz davor: {load[j]:+.0f} %   Spannung {volt:.1f} V")
                    print("      -> Arm festhalten! Ctrl+C beendet.\n")
                if volt < 10.5 and "volt" not in alarmed:
                    alarmed.add("volt")
                    print(f"\n\n!!!!! Spannung eingebrochen: {volt:.1f} V (Netzteil zu schwach / Wackelkontakt?)\n")
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        print("\n\nHoechste Last pro Gelenk: " + ", ".join(f"{SHORT[j]} {peak[j]:.0f} %" for j in JOINTS))
        print(f"Protokoll: {log_path}")
        try:
            robot.disconnect()
        finally:
            leader.disconnect()


if __name__ == "__main__":
    main()
