#!/usr/bin/env python
"""Aktuelle Stellung des Followers als feste Ruheposition speichern (rest_pose.json).
Dorthin faehrt der Follower am Ende jeder Aufnahme zurueck, bevor er kraftlos wird.

    Follower von Hand in die Ruheposition legen (stabil, zusammengeklappt), dann:
    python set_rest_pose.py
"""

import json
import os
from pathlib import Path

from lerobot.robots.so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

r = SOFollower(SOFollowerRobotConfig(port=os.environ.get("FOLLOWER_PORT", "/dev/so101_follower"),
                                     id=os.environ.get("FOLLOWER_ID", "grp4_follower")))
r.bus.connect()
pose = r.bus.sync_read("Present_Position", num_retry=3)
r.bus.disconnect(disable_torque=False)
out = Path(__file__).resolve().parent / "rest_pose.json"
out.write_text(json.dumps({"joints": pose}, indent=2))
print("Ruheposition gespeichert:", {k: round(v) for k, v in pose.items()}, "->", out)
