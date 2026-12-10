#!/usr/bin/env python
"""Nullstellung der Handgelenk-Drehung (wrist_roll) beider Arme neu setzen.

Der Rest der Kalibrierung bleibt unveraendert. Nach dem Ausfuehren zeigen beide Arme in der
Stellung, in der ihr sie beim Enter haltet, wrist_roll = 0 Grad. So liegt der Sprung -180/+180 Grad
genau gegenueber der normalen Haltung und wird im Betrieb nicht erreicht.

    python fix_wrist_roll.py
"""

from __future__ import annotations

import os

from lerobot.robots.so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import _HOMING_POSITION_DIAGRAM, SOFollower
from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader

MOTOR = "wrist_roll"


def main() -> None:
    follower = SOFollower(
        SOFollowerRobotConfig(
            port=os.environ.get("FOLLOWER_PORT", "/dev/so101_follower"),
            id=os.environ.get("FOLLOWER_ID", "grp4_follower"),
        )
    )
    leader = SOLeader(
        SOLeaderTeleopConfig(
            port=os.environ.get("LEADER_PORT", "/dev/so101_leader"),
            id=os.environ.get("LEADER_ID", "grp4_leader"),
        )
    )
    devices = {"Follower": follower, "Leader": leader}
    for dev in devices.values():
        if not dev.calibration:
            raise SystemExit(f"{dev.id}: keine Kalibrierdatei - zuerst kalibrieren.")
        dev.bus.connect()
        dev.bus.disable_torque()

    def show(title: str) -> None:
        print(title)
        for name, dev in devices.items():
            print(f"  {name:<9} wrist_roll = {dev.bus.sync_read('Present_Position', MOTOR, num_retry=3)[MOTOR]:7.1f} Grad")

    show("Vorher:")
    print(_HOMING_POSITION_DIAGRAM)
    input(
        "\nBeide Greifer in die NORMALE Haltung drehen, bei beiden Armen GLEICH\n"
        "(feste Backe unten, bewegliche Backe oben - wie im Bild oben).\n"
        "Dann Enter druecken ... "
    )
    for dev in devices.values():
        offsets = dev.bus.set_half_turn_homings(MOTOR)
        dev.calibration[MOTOR].homing_offset = offsets[MOTOR]
        dev.bus.write_calibration(dev.calibration)
        dev._save_calibration()
    show("\nNachher (sollte bei beiden ungefaehr 0 sein):")
    ok = all(dev.bus.is_calibrated for dev in devices.values())
    print("\nGespeichert." if ok else "\nWARNUNG: Kalibrierung passt nicht zu den Motoren!")
    for dev in devices.values():
        dev.bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
