#!/usr/bin/env python
"""lerobot-record mit Motor-Ueberwachung des Followers (wird von tower.py/sort.py statt
`lerobot-record` aufgerufen, gleiche Argumente).

10x pro Sekunde werden pro Gelenk Ziel, Ist-Position, Last, Fehlerstatus, Kraft und Spannung in eine
CSV geschrieben (Pfad aus MONITOR_LOG, wird angehaengt). Ausfaelle werden sofort im Terminal gemeldet.
Auswerten: python record_monitored.py --report <csv>
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
STATUS_BITS = {1: "Spannung", 2: "Sensor", 4: "Temperatur", 8: "Strom", 16: "Winkel", 32: "Ueberlast"}
FIELDS = ["time", "task"] + [f"{j}_{k}" for j in JOINTS for k in ("goal", "pos", "load", "status", "torque")] + ["volt"]
EVERY = 3  # bei 30 fps -> 10x pro Sekunde
SAG_DEG = 15  # Ist weicht so weit vom Ziel ab -> "sackt ab"


def status_text(v: int) -> str:
    return ", ".join(n for b, n in STATUS_BITS.items() if v & b) or "Kraft aus"


def load_pct(raw: int) -> float:
    """Present_Load in 0.1 %. LeRobot liefert das Vorzeichen schon dekodiert (negative Zahl)."""
    if raw < 0:
        return raw / 10
    mag = (raw & 0x3FF) / 10
    return -mag if raw & 0x400 else mag


def install_monitor(log_path: Path) -> None:
    from lerobot.robots.so_follower.so_follower import SOFollower

    new = not log_path.exists()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = log_path.open("a", newline="")
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()
    task = os.environ.get("MONITOR_TASK", "")
    st = {"n": 0, "goal": {}, "alarm": set()}

    orig_send, orig_obs = SOFollower.send_action, SOFollower.get_observation

    def send_action(self, action):  # type: ignore[no-untyped-def]
        st["goal"] = {j: float(action.get(f"{j}.pos", float("nan"))) for j in JOINTS}
        return orig_send(self, action)

    def get_observation(self):  # type: ignore[no-untyped-def]
        obs = orig_obs(self)
        st["n"] += 1
        if st["n"] % EVERY or not st["goal"]:
            return obs
        try:
            rd = lambda reg: self.bus.sync_read(reg, normalize=False, num_retry=1)  # noqa: E731
            load = {j: load_pct(v) for j, v in rd("Present_Load").items()}
            status, torque = rd("Status"), rd("Torque_Enable")
            volt = min(rd("Present_Voltage").values()) / 10
        except Exception as e:  # noqa: BLE001
            print(f"\n[Monitor] Lesefehler: {e}")
            return obs
        row = {"time": f"{time.time():.2f}", "task": task, "volt": volt}
        for j in JOINTS:
            pos = float(obs.get(f"{j}.pos", float("nan")))
            row |= {f"{j}_goal": f"{st['goal'][j]:.1f}", f"{j}_pos": f"{pos:.1f}", f"{j}_load": f"{load[j]:.1f}",
                    f"{j}_status": status[j], f"{j}_torque": torque[j]}
            if (status[j] or not torque[j]) and j not in st["alarm"]:
                st["alarm"].add(j)
                print(f"\n\n!!!!! [Monitor] {j} AUSGEFALLEN: {status_text(status[j])}  "
                      f"(Last {load[j]:+.0f} %, Ziel {st['goal'][j]:.0f}, ist {pos:.0f}, {volt:.1f} V)\n")
        w.writerow(row)
        f.flush()
        return obs

    SOFollower.send_action = send_action  # type: ignore[method-assign]
    SOFollower.get_observation = get_observation  # type: ignore[method-assign]


LIVE_DIR = Path("/tmp/grp4_live")


def install_live_frames() -> None:
    """Kamerabilder 10x/s als JPG ablegen, live_view.py zeigt sie an (statt Rerun-Fenster)."""
    import cv2
    from lerobot.robots.so_follower.so_follower import SOFollower

    LIVE_DIR.mkdir(exist_ok=True)
    orig_obs = SOFollower.get_observation
    st = {"n": 0}

    def get_observation(self):  # type: ignore[no-untyped-def]
        obs = orig_obs(self)
        st["n"] += 1
        if st["n"] % 3 == 0:
            for cam in self.cameras:
                img = obs.get(cam)
                if img is not None:
                    tmp = LIVE_DIR / f".{cam}.jpg"
                    cv2.imwrite(str(tmp), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
                    os.replace(tmp, LIVE_DIR / f"{cam}.jpg")
        return obs

    SOFollower.get_observation = get_observation  # type: ignore[method-assign]


def install_soft_landing() -> None:
    """Beim Verbinden liegt der Arm kraftlos in seiner Ruheposition -> die merken wir uns.
    Am Ende (disconnect) faehrt er sanft dorthin zurueck, BEVOR die Kraft abgeschaltet wird.
    Sonst faellt er am Ende jeder Episode aus der Stellung, in der er gerade ist, herunter."""
    from lerobot.robots.so_follower.so_follower import SOFollower

    orig_connect, orig_disconnect = SOFollower.connect, SOFollower.disconnect

    def connect(self, *a, **kw):  # type: ignore[no-untyped-def]
        orig_connect(self, *a, **kw)
        try:
            now = self.bus.sync_read("Present_Position", num_retry=3)
            rest_file = Path(__file__).resolve().parent / "rest_pose.json"
            if rest_file.exists():
                import json

                self._rest_pose = json.loads(rest_file.read_text())["joints"]
                off = max(abs(now[j] - self._rest_pose[j]) for j in self._rest_pose if j != "gripper")
                print("[Ruhe] feste Ruheposition aus rest_pose.json")
                if off > 15:
                    print(f"\n!!! [Ruhe] Der Follower steht NICHT in der Ruheposition (bis {off:.0f} Grad daneben).\n"
                          "!!! Leader in die Ruheposition legen - der Follower folgt ihm gleich.\n")
            else:
                self._rest_pose = now
                print("[Ruhe] Ruheposition gemerkt:", {k: round(v) for k, v in now.items()})
        except Exception as e:  # noqa: BLE001
            print(f"[Ruhe] konnte Ruheposition nicht lesen: {e}")

    def disconnect(self):  # type: ignore[no-untyped-def]
        rest = getattr(self, "_rest_pose", None)
        if rest and self.bus.is_connected:
            try:
                start = self.bus.sync_read("Present_Position", num_retry=3)
                dist = max(abs(rest[j] - start[j]) for j in rest if j != "gripper")
                if dist > 3:
                    if os.environ.get("CONFIRM_RETURN") == "1":
                        input(f"\n[Ruhe] Episode fertig. Follower haelt noch. Enter = sanft zurueck in die "
                              f"Ruheposition ({dist:.0f} Grad), danach kraftlos ")
                        start = self.bus.sync_read("Present_Position", num_retry=3)
                    print(f"[Ruhe] Follower faehrt zurueck in die Ruheposition ...")
                    steps = max(45, int(dist / 40 * 30))  # ~40 Grad/s, mind. 1.5 s
                    for i in range(1, steps + 1):
                        a = i / steps
                        a = a * a * (3 - 2 * a)
                        self.bus.sync_write("Goal_Position", {j: start[j] + a * (rest[j] - start[j]) for j in rest})
                        time.sleep(1 / 30)
                    time.sleep(0.5)
            except Exception as e:  # noqa: BLE001
                print(f"[Ruhe] Zurueckfahren fehlgeschlagen: {e}")
        orig_disconnect(self)

    SOFollower.connect = connect  # type: ignore[method-assign]
    SOFollower.disconnect = disconnect  # type: ignore[method-assign]


def report(log_path: Path, since: float = 0.0) -> str:
    """Kurze Auswertung: Ausfaelle, Absacken, hoechste Last, niedrigste Spannung."""
    if not log_path.exists():
        return "Kein Monitor-Protokoll vorhanden."
    rows = [r for r in csv.DictReader(log_path.open()) if float(r["time"]) >= since]
    if not rows:
        return "Monitor: keine Daten."
    t0 = float(rows[0]["time"])
    lines = [f"Monitor-Auswertung ({len(rows)} Messungen, {log_path.name})"]
    events = []
    peak = dict.fromkeys(JOINTS, 0.0)
    sag_on: dict[str, bool] = dict.fromkeys(JOINTS, False)
    fail_on: dict[str, bool] = dict.fromkeys(JOINTS, False)
    for r in rows:
        t = float(r["time"]) - t0
        for j in JOINTS:
            load, status, torque = float(r[f"{j}_load"]), int(r[f"{j}_status"]), int(r[f"{j}_torque"])
            peak[j] = max(peak[j], abs(load))
            fail = bool(status or not torque)
            if fail and not fail_on[j]:  # nur Beginn eines Ausfalls melden
                events.append(f"  {t:7.1f}s  {r['task'][:45]:45s} {j}: {status_text(status)} (Last {load:+.0f} %)")
            fail_on[j] = fail
            dev = abs(float(r[f"{j}_pos"]) - float(r[f"{j}_goal"]))
            sag = j in ("shoulder_lift", "elbow_flex", "wrist_flex") and dev > SAG_DEG
            if sag and not sag_on[j]:
                events.append(f"  {t:7.1f}s  {r['task'][:45]:45s} {j}: weicht {dev:.0f} Grad vom Ziel ab "
                              f"(Ziel {float(r[f'{j}_goal']):.0f}, ist {float(r[f'{j}_pos']):.0f}, Last {load:+.0f} %)")
            sag_on[j] = sag
    volt = min(float(r["volt"]) for r in rows)
    lines.append("Hoechste Last: " + ", ".join(f"{j} {peak[j]:.0f}%" for j in JOINTS))
    lines.append(f"Niedrigste Spannung: {volt:.1f} V" + ("  <-- zu niedrig!" if volt < 10.5 else ""))
    if events:
        lines.append(f"AUFFAELLIGKEITEN ({len(events)}, erste 30):")
        # gleiche Meldungen hintereinander zusammenfassen
        lines += list(dict.fromkeys(events))[:30]
    else:
        lines.append("Keine Ausfaelle, kein Absacken.")
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--report":
        print(report(Path(sys.argv[2])))
        return
    log = os.environ.get("MONITOR_LOG")
    if log:
        install_monitor(Path(log))
    install_soft_landing()
    install_live_frames()
    from lerobot.scripts.lerobot_record import main as record_main

    sys.argv = ["lerobot-record"] + sys.argv[1:]
    record_main()


if __name__ == "__main__":
    main()
