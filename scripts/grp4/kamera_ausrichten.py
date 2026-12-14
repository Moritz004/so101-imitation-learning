#!/usr/bin/env python
"""Uebersichtskamera nach einem Verrutschen wieder genau ausrichten (Live-Fenster).

    python kamera_ausrichten.py           live ausrichten: Bild jetzt + Referenz uebereinander, Hinweise in Text
    python kamera_ausrichten.py --neu     aktuelles Bild als neue Referenz speichern (kamera_referenz.png)
    python kamera_ausrichten.py --messen  nur einmal messen (ohne Fenster)

Gemessen wird am Hintergrund (Raum rechts oben), Papier und Arm duerfen also anders liegen.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import vision

REF = Path(__file__).resolve().parent / "kamera_referenz.png"
OK_DEG, OK_PX = 1.0, 6  # ab hier gilt "passt"
_sift = cv2.SIFT_create(3000)


def features(img: np.ndarray):  # type: ignore[no-untyped-def]
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[0:215, 270:640] = 255
    return _sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mask)


def measure(ref_feat, img: np.ndarray) -> tuple[float, float, float] | None:  # type: ignore[no-untyped-def]
    """(Drehung in Grad, Versatz x, Versatz y) des Bildes gegen die Referenz, None = nicht messbar."""
    k1, d1 = ref_feat
    k2, d2 = features(img)
    if d1 is None or d2 is None or len(k2) < 10:
        return None
    good = [p[0] for p in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 8:
        return None
    a = np.float32([k1[m.queryIdx].pt for m in good])
    b = np.float32([k2[m.trainIdx].pt for m in good])
    mat, inl = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=4)
    if mat is None or inl.sum() < 8:
        return None
    c = np.array([500.0, 100.0])
    dx, dy = mat[:, :2] @ c + mat[:, 2] - c
    return float(np.degrees(np.arctan2(mat[1, 0], mat[0, 0]))), float(dx), float(dy)


def hint(m: tuple[float, float, float] | None) -> tuple[str, bool]:
    if m is None:
        return "Kann nicht messen: Kamera zu weit verdreht oder verdeckt", False
    deg, dx, dy = m
    if abs(deg) > OK_DEG:  # zuerst drehen, der Versatz stimmt erst danach
        way = "GEGEN den Uhrzeigersinn" if deg < 0 else "IM Uhrzeigersinn"
        return f"Kamera {abs(deg):.1f} Grad {way} drehen (in Blickrichtung gesehen)", False
    todo = []
    if abs(dx) > OK_PX:
        todo.append(f"nach {'rechts' if dx > 0 else 'links'} schwenken ({abs(dx):.0f} px)")
    if abs(dy) > OK_PX:
        todo.append(f"nach {'unten' if dy > 0 else 'oben'} neigen ({abs(dy):.0f} px)")
    return ("Kamera " + " und ".join(todo), False) if todo else ("PASST! Kamera jetzt festschrauben.", True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--neu", action="store_true")
    p.add_argument("--messen", action="store_true")
    args = p.parse_args()
    cfg = vision.load_config()
    if args.neu:
        cv2.imwrite(str(REF), vision.grab_frame(cfg))
        print(f"Neue Referenz gespeichert: {REF}")
        return
    ref = cv2.imread(str(REF))
    if ref is None:
        sys.exit(f"{REF} fehlt. Zuerst: python kamera_ausrichten.py --neu")
    rf = features(ref)
    if args.messen:
        m = measure(rf, vision.grab_frame(cfg))
        print(m, "->", hint(m)[0])
        return

    import tkinter as tk

    from PIL import Image, ImageTk

    cap = vision.open_camera(cfg)
    root = tk.Tk()
    root.title("Uebersichtskamera ausrichten")
    msg = tk.StringVar(value="messe ...")
    lab = tk.Label(root, textvariable=msg, font=("TkDefaultFont", 18, "bold"), fg="white", bg="#a00000", pady=10)
    lab.pack(fill="x")
    pic = tk.Label(root)
    pic.pack()
    tk.Label(root, text="Referenz und Live-Bild uebereinander: Doppelte Kanten muessen verschwinden.").pack()
    tk.Button(root, text="Beenden", command=root.destroy).pack(fill="x")

    def update() -> None:
        ok, frame = cap.read()
        if ok:
            text, good = hint(measure(rf, frame))
            msg.set(text)
            lab.configure(bg="#007000" if good else "#a00000")
            vis = cv2.resize(cv2.addWeighted(ref, 0.5, frame, 0.5, 0), (960, 720))
            img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
            pic.configure(image=img)
            pic.image = img  # type: ignore[attr-defined]
        root.after(60, update)

    update()
    root.mainloop()
    cap.release()


if __name__ == "__main__":
    main()
