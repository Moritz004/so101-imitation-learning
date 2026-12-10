#!/usr/bin/env python
"""Nullstellung eines Gelenks (Standard: Basis / shoulder_pan) bei beiden Armen festlegen.

LeRobot rechnet in Grad und nimmt die MITTE des kalibrierten Bereichs als 0 Grad. Ist der Bereich
nicht symmetrisch um "gerade nach vorne", zeigt der Follower schraeg, obwohl der Leader gerade steht.
Dieses Skript legt den Bereich bei beiden Armen symmetrisch um die Stellung, in der ihr sie beim
Enter haltet. Die Bereichsbreite bleibt (mindestens) erhalten; die Nullstellung der Motoren
(Homing) wird nicht veraendert.

    python fix_zero.py                 Basis (shoulder_pan)
    python fix_zero.py elbow_flex      anderes Gelenk
"""

from __future__ import annotations

import os
import sys

from lerobot.robots.so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
MAX_RAW = 4095


def main() -> None:
    joint = sys.argv[1] if len(sys.argv) > 1 else "shoulder_pan"
    if joint not in JOINTS:
        sys.exit(f"Gelenk muss eines von {JOINTS} sein")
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
        dev.bus.disable_torque()
        if not dev.bus.is_calibrated:
            dev.bus.write_calibration(dev.calibration)

    def show(title: str) -> None:
        print(title)
        for name, dev in devices.items():
            print(f"  {name:<9} {joint} = {dev.bus.sync_read('Present_Position', joint, num_retry=3)[joint]:7.1f} Grad")

    show("Vorher:")
    hint = "gerade nach vorne (rechtwinklig zur Tischkante)" if joint == "shoulder_pan" else "in die gewuenschte 0-Stellung"
    input(f"\nBeide Arme mit {joint} {hint} stellen, bei beiden GLEICH. Dann Enter ... ")

    for name, dev in devices.items():
        c = dev.calibration[joint]
        raw = dev.bus.sync_read("Present_Position", joint, normalize=False, num_retry=3)[joint]
        half = max(raw - c.range_min, c.range_max - raw)
        half = min(half, raw, MAX_RAW - raw)  # nicht ueber 0/4095 hinaus
        old = (c.range_min, c.range_max)
        c.range_min, c.range_max = raw - half, raw + half
        print(f"  {name:<9} Bereich {old[0]}-{old[1]} -> {c.range_min}-{c.range_max}")
        dev.bus.write_calibration(dev.calibration)
        dev._save_calibration()
    show("\nNachher (sollte bei beiden ungefaehr 0 sein):")
    ok = all(dev.bus.is_calibrated for dev in devices.values())
    print("Gespeichert." if ok else "WARNUNG: Kalibrierung passt nicht zu den Motoren!")
    for dev in devices.values():
        dev.bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
