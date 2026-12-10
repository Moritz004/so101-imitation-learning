#!/usr/bin/env python
"""grp4-Kalibrierung in die Motoren schreiben, falls dort etwas anderes steht.

Die Arme werden ueber den USB-Umschalter auch von einem anderen Rechner benutzt. Kalibriert dort
jemand, stehen andere Werte in den Motoren, und LeRobot wartet beim Start auf eine Eingabe
("Press ENTER to use provided calibration file ..."). Dieses Skript schreibt die grp4-Dateien
vorher ohne Rueckfrage zurueck. Wird von teleop.sh, record_tower.sh und run_tower.sh aufgerufen.

    python apply_calibration.py            beide Arme
    python apply_calibration.py follower   nur den Follower
"""

from __future__ import annotations

import os
import sys

from lerobot.robots.so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader


def main() -> None:
    arms = sys.argv[1:] or ["follower", "leader"]
    devices = {}
    if "follower" in arms:
        devices["Follower"] = SOFollower(
            SOFollowerRobotConfig(
                port=os.environ.get("FOLLOWER_PORT", "/dev/so101_follower"),
                id=os.environ.get("FOLLOWER_ID", "grp4_follower"),
            )
        )
    if "leader" in arms:
        devices["Leader"] = SOLeader(
            SOLeaderTeleopConfig(
                port=os.environ.get("LEADER_PORT", "/dev/so101_leader"),
                id=os.environ.get("LEADER_ID", "grp4_leader"),
            )
        )
    failed = False
    for name, dev in devices.items():
        if not dev.calibration:
            print(f"[WARNUNG] {name}: keine Kalibrierdatei {dev.id} - zuerst kalibrieren.")
            failed = True
            continue
        dev.bus.connect()
        if dev.bus.is_calibrated:
            print(f"[OK] {name}: Kalibrierung passt")
        else:
            dev.bus.disable_torque()
            dev.bus.write_calibration(dev.calibration)
            ok = dev.bus.is_calibrated
            failed |= not ok
            print(
                f"[OK] {name}: fremde Kalibrierung in den Motoren -> grp4-Kalibrierung geschrieben"
                if ok
                else f"[FEHLER] {name}: Kalibrierung liess sich nicht schreiben"
            )
        dev.bus.disconnect(disable_torque=False)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
