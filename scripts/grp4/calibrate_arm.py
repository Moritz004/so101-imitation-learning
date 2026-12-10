#!/usr/bin/env python
"""Arm kalibrieren - wie lerobot-calibrate, aber mit deutlicherer Anzeige.

Unterschiede zu lerobot-calibrate:
  * Vor der Aufnahme des Bewegungsbereichs werden alte Tastendruecke verworfen
    (ein doppeltes Enter beendet die Aufnahme sonst sofort).
  * Die Tabelle zeigt einen Zaehler (laeuft das Programm noch?) und wie weit jedes Gelenk bewegt wurde.
  * Enter wird erst angenommen, wenn sich alle Gelenke genug bewegt haben.
Gespeichert wird genau wie bei lerobot-calibrate (gleiche Datei, gleiches Format).

    python calibrate_arm.py leader
    python calibrate_arm.py follower
"""

from __future__ import annotations

import os
import select
import sys
import termios
import time

from lerobot.motors.motors_bus import SerialMotorsBus

MIN_SPAN = 300  # so weit muss jedes Gelenk mindestens bewegt werden (Rohwerte, 4096 = eine Umdrehung)
MAX_SPAN = 3800  # mehr geht mechanisch nicht -> der Wert ist ueber 0/4095 gesprungen (Mittelstellung falsch)

ARMS = {
    "leader": [
        "--teleop.type=so101_leader",
        f"--teleop.port={os.environ.get('LEADER_PORT', '/dev/so101_leader')}",
        f"--teleop.id={os.environ.get('LEADER_ID', 'grp4_leader')}",
    ],
    "follower": [
        "--robot.type=so101_follower",
        f"--robot.port={os.environ.get('FOLLOWER_PORT', '/dev/so101_follower')}",
        f"--robot.id={os.environ.get('FOLLOWER_ID', 'grp4_follower')}",
    ],
}


def flush_stdin() -> None:
    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except termios.error:
        pass


def enter_pressed() -> bool:
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    return bool(ready) and sys.stdin.readline() is not None


def record_ranges_of_motion(self, motors=None, display_values: bool = True):  # noqa: ANN001, ANN201
    names = self._get_motors_list(motors)
    time.sleep(0.3)
    flush_stdin()
    start = self.sync_read("Present_Position", names, normalize=False, num_retry=5)
    mins, maxes = dict(start), dict(start)
    lines = len(names) + 5
    print("\n>>> JETZT jedes Gelenk langsam bis zu beiden Anschlaegen bewegen <<<\n" + "\n" * lines, end="")
    tick = 0
    warning = ""
    while True:
        tick += 1
        pos = self.sync_read("Present_Position", names, normalize=False, num_retry=5)
        for m in names:
            mins[m] = min(mins[m], pos[m])
            maxes[m] = max(maxes[m], pos[m])
        todo = [m for m in names if maxes[m] - mins[m] < MIN_SPAN]
        wrapped = [m for m in names if maxes[m] - mins[m] > MAX_SPAN]
        out = [f"Messung #{tick}   (Zaehler muss laufen)", f"{'GELENK':<15}|{'MIN':>6} |{'JETZT':>6} |{'MAX':>6} | BEREICH"]
        for m in names:
            span = maxes[m] - mins[m]
            mark = "UEBERLAUF!" if span > MAX_SPAN else "ok" if span >= MIN_SPAN else "<- noch bewegen"
            out.append(f"{m:<15}|{mins[m]:>6} |{pos[m]:>6} |{maxes[m]:>6} | {span:5d} {mark}")
        if wrapped:
            out.append(f"FEHLER {', '.join(wrapped)}: Mittelstellung war falsch. Ctrl+C und neu starten!")
        else:
            out.append("Fertig? Enter druecken." if not todo else f"Noch zu bewegen: {', '.join(todo)}")
        out.append(warning)
        print(f"\033[{lines}A" + "\n".join(f"{line:<75}" for line in out), flush=True)

        if enter_pressed():
            if not todo and not wrapped:
                print()
                return mins, maxes
            warning = "Enter ignoriert - " + (
                "Ueberlauf, bitte neu starten (Ctrl+C)" if wrapped else f"erst {', '.join(todo)} bewegen!"
            )
        time.sleep(0.03)


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ARMS:
        sys.exit("Aufruf: python calibrate_arm.py leader|follower")
    SerialMotorsBus.record_ranges_of_motion = record_ranges_of_motion  # type: ignore[method-assign]

    from lerobot.scripts.lerobot_calibrate import main as calibrate_main

    sys.argv = ["lerobot-calibrate", *ARMS[sys.argv[1]]]
    calibrate_main()


if __name__ == "__main__":
    main()
