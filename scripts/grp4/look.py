#!/usr/bin/env python
"""Von oben in die blaue Box schauen: Arm faehrt in eine gespeicherte "Schau-Position" ueber der Box,
die Greifer-Kamera macht ein Bild, der Arm faehrt zurueck in die Position, aus der er kam.

Von oben ist viel besser zu sehen, welcher Klotz OBEN liegt (frei) und welcher verdeckt ist, als mit
der weit entfernten Uebersichtskamera. Turm und Farbflaechen prueft weiterhin die Uebersichtskamera.

Einrichten (einmalig, in dieser Reihenfolge):
    python look.py pose        Schau-Position festlegen: Arm von Hand ueber die Box fuehren,
                               im Fenster sieht man live das Bild der Greifer-Kamera -> Speichern
    python look.py calibrate   Arm faehrt in die Schau-Position, dann Farb-Kalibrierung fuer die
                               Greifer-Kamera (Anleitung im Fenster), danach zurueck
    python look.py test        Einmal hinfahren, Box ansehen, Ergebnis anzeigen (Bild in results/)

WICHTIG: Vorher den Arm in seine RUHEPOSITION legen (zusammengeklappt, verdeckt nichts). Nach dem
Schauen faehrt er dorthin zurueck und wird kraftlos geschaltet - die Ruheposition muss also auch
ohne Motorkraft stabil liegen.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import vision

HERE = Path(__file__).resolve().parent
POSE_FILE = HERE / "look_pose.json"
WRIST_CONFIG = HERE / "vision_wrist.json"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SPEED_DEG_S = 45.0  # Fahrgeschwindigkeit
FPS = 30

WRIST_DEFAULTS = {
    "mode": "wrist",  # ganzes Bild = Box, keine Zonen
    "camera": os.environ.get("WRIST_CAM", "/dev/wrist_camera"),
    "min_area": 600,
    "free_ratio": 0.75,
}


def enabled() -> bool:
    return POSE_FILE.exists() and WRIST_CONFIG.exists()


def wrist_config() -> dict:
    cfg = vision.load_config(WRIST_CONFIG)
    if not WRIST_CONFIG.exists():
        cfg.update(WRIST_DEFAULTS)
    cfg["mode"] = "wrist"
    cfg["camera"] = os.environ.get("WRIST_CAM", cfg.get("camera", "/dev/wrist_camera"))
    return cfg


# --------------------------------------------------------------------------- Arm


class Arm:
    """Follower direkt ansteuern (ohne Kameras). Kraft erst an, wenn Ziel = aktuelle Position."""

    def __init__(self) -> None:
        from lerobot.robots.so_follower import SOFollowerRobotConfig
        from lerobot.robots.so_follower.so_follower import SOFollower

        self.robot = SOFollower(
            SOFollowerRobotConfig(
                port=os.environ.get("FOLLOWER_PORT", "/dev/so101_follower"),
                id=os.environ.get("FOLLOWER_ID", "grp4_follower"),
            )
        )
        if not self.robot.calibration:
            sys.exit("Follower ist nicht kalibriert.")
        self.bus = self.robot.bus

    def connect(self, torque: bool = True) -> None:
        self.bus.connect()
        self.bus.disable_torque()
        if not self.bus.is_calibrated:
            self.bus.write_calibration(self.robot.calibration)
        if torque:
            # Ziel = aktuelle Position, damit beim Einschalten nichts springt
            raw = self.bus.sync_read("Present_Position", normalize=False, num_retry=5)
            self.bus.sync_write("Goal_Position", raw, normalize=False)
            self.robot.configure()  # schaltet die Kraft wieder ein

    def positions(self) -> dict[str, float]:
        return self.bus.sync_read("Present_Position", num_retry=5)

    def move_to(self, target: dict[str, float], min_time: float = 1.5) -> None:
        start = self.positions()
        roll = abs(target["wrist_roll"] - start["wrist_roll"])
        if roll > 120:
            raise RuntimeError(
                f"Handgelenk muesste sich um {roll:.0f} Grad drehen (von {start['wrist_roll']:.0f} auf "
                f"{target['wrist_roll']:.0f}) - abgebrochen, damit sich keine Kabel verdrehen. "
                "Greifer in die normale Haltung drehen (feste Backe unten) und es nochmal versuchen."
            )
        dist = max(abs(target[j] - start[j]) for j in JOINTS if j != "gripper")
        duration = max(min_time, dist / SPEED_DEG_S)
        steps = max(1, int(duration * FPS))
        for i in range(1, steps + 1):
            a = i / steps
            a = a * a * (3 - 2 * a)  # sanft anfahren und abbremsen
            self.bus.sync_write("Goal_Position", {j: start[j] + a * (target[j] - start[j]) for j in JOINTS})
            time.sleep(1 / FPS)
        time.sleep(0.6)  # ausschwingen lassen

    def report(self, target: dict[str, float], title: str) -> bool:
        """Erreichte Stellung mit dem Ziel vergleichen, Motorfehler anzeigen."""
        now = self.positions()
        try:
            status = self.bus.sync_read("Status", normalize=False)
        except Exception:  # noqa: BLE001
            status = {}
        print(f"\n{title}")
        print(f"  {'Gelenk':14s} {'Ziel':>7s} {'erreicht':>9s} {'Abw.':>6s}  Motorstatus")
        ok = True
        for j in JOINTS:
            dev = now[j] - target[j]
            bad = abs(dev) > (15 if j == "gripper" else 8)
            err = status.get(j, 0)
            ok &= not bad and not err
            note = ("  <-- NICHT erreicht" if bad else "") + (f"  FEHLER {err}" + (" (Ueberlast)" if err & 32 else "") if err else "")
            print(f"  {j:14s} {target[j]:7.1f} {now[j]:9.1f} {dev:+6.1f}  {note}")
        return ok

    def release(self) -> None:
        self.bus.disconnect(disable_torque=True)


def rest_pose() -> dict[str, float] | None:
    """Feste Ruheposition (rest_pose.json), dorthin faehrt der Arm nach dem Schauen zurueck."""
    f = HERE / "rest_pose.json"
    return json.loads(f.read_text())["joints"] if f.exists() else None


def load_pose() -> dict[str, float]:
    if not POSE_FILE.exists():
        sys.exit("Keine Schau-Position gespeichert. Zuerst: python look.py pose")
    return json.loads(POSE_FILE.read_text())["joints"]


def look_box(save: Path | None = None) -> vision.Scene:
    """Hinfahren, Bild machen, zurueckfahren. Gibt die Szene der Box zurueck."""
    cfg = wrist_config()
    arm = Arm()
    arm.connect()
    home = rest_pose() or arm.positions()
    try:
        pose = load_pose()
        arm.move_to(pose)
        if not arm.report(pose, "Schau-Position:"):
            print("WARNUNG: Schau-Position nicht richtig erreicht - Bild kann falsch sein.")
        frame = vision.grab_frame(cfg, warmup=10)
    finally:
        arm.move_to(home)
        arm.release()
    scene = vision.observe(frame, cfg)
    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save), vision.draw(frame, scene, "Box von oben"))
    return scene


# --------------------------------------------------------------------------- Befehle


def cmd_pose() -> None:
    import tkinter as tk
    from tkinter import ttk

    from PIL import Image, ImageTk

    cfg = wrist_config()
    arm = Arm()
    arm.connect(torque=False)
    cap = vision.open_camera(cfg)

    root = tk.Tk()
    root.title("Schau-Position festlegen")
    img = ttk.Label(root)
    img.grid(row=0, column=0, padx=5, pady=5)
    side = ttk.Frame(root)
    side.grid(row=0, column=1, sticky="n", padx=8, pady=5)
    tk.Label(
        side,
        wraplength=300,
        justify="left",
        bg="#fff6c8",
        padx=6,
        pady=6,
        font=("TkDefaultFont", 11),
        text="Der Arm ist ohne Kraft. Fuehrt ihn von Hand so ueber die blaue Box, dass die "
        "Greifer-Kamera von OBEN in die Box schaut:\n\n"
        "- die ganze Box-Innenseite ist im Bild\n"
        "- moeglichst wenig ausserhalb der Box\n"
        "- Abstand so, dass ein Klotz gross zu sehen ist\n"
        "- der Arm beruehrt nichts\n\n"
        "Arm festhalten und 'Position speichern' druecken. Danach den Arm zurueck in die "
        "Ruheposition legen.",
    ).pack(fill="x")
    pos_var = tk.StringVar()
    ttk.Label(side, textvariable=pos_var, font=("TkFixedFont", 10), justify="left").pack(anchor="w", pady=8)
    msg = tk.StringVar()

    def save() -> None:
        pose = arm.positions()
        POSE_FILE.write_text(json.dumps({"joints": pose}, indent=2))
        msg.set(f"Gespeichert in {POSE_FILE.name}.\nArm zurueck in die Ruheposition legen,\ndann 'Beenden'.")
        print("Schau-Position gespeichert:", {k: round(v, 1) for k, v in pose.items()})

    ttk.Button(side, text="Position speichern", command=save).pack(fill="x")
    ttk.Label(side, textvariable=msg, foreground="#006000").pack(anchor="w", pady=6)
    ttk.Button(side, text="Beenden", command=root.destroy).pack(fill="x")

    def update() -> None:
        ok, frame = cap.read()
        if ok:
            tk_img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            img.configure(image=tk_img)
            img.image = tk_img  # type: ignore[attr-defined]
            if float(np.mean(frame)) < 8:
                msg.set("Bild ist schwarz - Greifer-Kamera verdeckt oder nicht angeschlossen?")
        try:
            pos_var.set("\n".join(f"{j:<14}{v:7.1f}" for j, v in arm.positions().items()))
        except Exception:  # noqa: BLE001
            pass
        root.after(60, update)

    update()
    root.mainloop()
    cap.release()
    arm.bus.disconnect(disable_torque=False)


def cmd_calibrate() -> None:
    cfg = wrist_config()
    arm = Arm()
    arm.connect()
    home = rest_pose() or arm.positions()
    try:
        print("Fahre in die Schau-Position ...")
        pose = load_pose()
        arm.move_to(pose)
        if not arm.report(pose, "Schau-Position:"):
            print("\nWARNUNG: Die Schau-Position wurde nicht richtig erreicht (siehe oben).")
        vision.calibrate(cfg, WRIST_CONFIG)
    finally:
        print("Fahre zurueck ...")
        arm.move_to(home)
        arm.release()


def cmd_test() -> None:
    out = HERE / "results" / "look_test.jpg"
    scene = look_box(out)
    print(json.dumps(scene.summary(), indent=2))
    print(f"Bild: {out}")


def main() -> None:
    cmds = {"pose": cmd_pose, "calibrate": cmd_calibrate, "test": cmd_test}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]]()


if __name__ == "__main__":
    main()
