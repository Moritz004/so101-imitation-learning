#!/usr/bin/env python
"""Aufbau (Kamera, Papier, Arm) mit den Trainingsdaten vergleichen. Bewegt den Arm nicht.

    python aufbau_pruefen.py             Live-Fenster: Trainingsbild und Kamera uebereinander, mit Anweisungen
    python aufbau_pruefen.py --messen    einmal messen, nur Text
    python aufbau_pruefen.py --ref 49    gegen eine andere Episode aus datasets/sort (Standard 0 = Donnerstag, Runde 1:
                                         Gelb vorne, Orange Mitte, Gruen hinten)

Reihenfolge: 1) Kamera drehen (gemessen am Raum im Hintergrund), 2) Kamera schwenken, bis der ARMFUSS am selben Ort ist,
3) Papier schieben, bis die Kreidefelder zum Armfuss gleich liegen wie im Training.
Der Arm muss in der Ruheposition stehen.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import vision

HERE = Path(__file__).resolve().parent
KEY = "videos/observation.images.top/"
OK_DEG, OK_PX, OK_PAPIER = 0.7, 5, 4  # so stark schwankt es auch innerhalb der Trainingsdaten
_sift = cv2.SIFT_create(6000, contrastThreshold=0.01)  # empfindlich: abends ist der Hintergrund dunkel


def trainingsbild(ep: int) -> np.ndarray:
    import pandas as pd

    # neuer Datensatz, sobald er eine Episode hat; vorher der alte
    neu = HERE / "datasets" / "felder"
    root = neu if list((neu / "meta/episodes").glob("*/*.parquet")) else HERE / "old" / "datasets" / "sort"
    e = pd.concat(pd.read_parquet(f) for f in sorted((root / "meta/episodes").glob("*/*.parquet")))
    r = e.set_index("episode_index").loc[ep]
    video = root / f"{KEY}chunk-{r[KEY + 'chunk_index']:03d}/file-{r[KEY + 'file_index']:03d}.mp4"
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{r[KEY + 'from_timestamp'] + 0.1:.3f}", "-i", str(video),
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(480, 640, 3).copy()


def merkmale(img: np.ndarray, x0: int, y0: int, x1: int, y1: int):  # type: ignore[no-untyped-def]
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[y0:y1, x0:x1] = 255
    return _sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mask)


def abbildung(a, b, minimum: int = 8) -> np.ndarray | None:  # type: ignore[no-untyped-def]
    """Verschiebung + Drehung, die die Merkmale a auf b abbildet."""
    if a[1] is None or b[1] is None or len(b[0]) < 2:
        return None
    good = [p[0] for p in cv2.BFMatcher().knnMatch(a[1], b[1], k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < minimum:
        return None
    mat, inl = cv2.estimateAffinePartial2D(np.float32([a[0][m.queryIdx].pt for m in good]),
                                           np.float32([b[0][m.trainIdx].pt for m in good]), ransacReprojThreshold=3)
    return mat if mat is not None and inl.sum() >= minimum else None


def versatz(mat: np.ndarray, punkt: tuple[float, float]) -> np.ndarray:
    return mat[:, :2] @ np.array(punkt) + mat[:, 2] - np.array(punkt)


class Vergleich:
    RAUM, PAPIER, FUSS = (300, 0, 640, 135), (200, 222, 336, 395), (462, 272, 522, 318)

    def __init__(self, ref: np.ndarray, weitere: list[np.ndarray] | None = None) -> None:
        """weitere: zusaetzliche Bilder mit derselben Kamera-Stellung, machen die Drehung zuverlaessiger."""
        self.ref, self.papier = ref, merkmale(ref, *self.PAPIER)
        self.raum = [merkmale(b, *self.RAUM) for b in [ref, *(weitere or [])]]
        self.werte: dict = {}

    def fuss(self, img: np.ndarray) -> np.ndarray | None:
        """Versatz des Armfusses (Vorlage aus dem Trainingsbild suchen)."""
        x0, y0, x1, y1 = self.FUSS
        r = 40
        g = [cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (3, 3), 0) for i in (self.ref, img)]
        m = cv2.matchTemplate(g[1][y0 - r : y1 + r, x0 - r : x1 + r], g[0][y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
        _, guete, _, (mx, my) = cv2.minMaxLoc(m)
        self.werte["Guete Fuss"] = round(float(guete), 2)
        return np.array([mx - r, my - r], float) if guete > 0.6 else None

    def werte_von(self, img: np.ndarray) -> dict:
        """Messwerte eines Bildes; fehlt ein Wert, war er nicht messbar."""
        self.werte = {}
        jetzt = merkmale(img, *self.RAUM)
        mats = [k for k in (abbildung(r, jetzt) for r in self.raum) if k is not None]
        # die Kamera steht immer gleich weit weg -> andere Vergroesserung = falsch zugeordnet
        grad = [np.degrees(np.arctan2(k[1, 0], k[0, 0])) for k in mats if abs(np.hypot(k[0, 0], k[1, 0]) - 1) < 0.05]
        if not grad:
            return self.werte
        deg = float(np.median(grad))
        self.werte["Kamera Grad"] = round(deg, 1)
        # Drehung herausrechnen, damit Schwenk und Papier schon vorher stimmen
        gerade = cv2.warpAffine(img, cv2.getRotationMatrix2D((470, 70), deg, 1), (640, 480))
        f = self.fuss(gerade)
        p = abbildung(self.papier, merkmale(gerade, *self.PAPIER))
        if f is not None:
            self.werte["Armfuss"] = tuple(f.astype(int).tolist())
        if f is not None and p is not None:
            rest = np.mean([versatz(p, q) for q in ((320, 247), (303, 329))], axis=0) - f
            self.werte["Papier zum Arm"] = tuple(np.round(rest, 1).tolist())
            self.werte["Papier Grad"] = round(float(np.degrees(np.arctan2(p[1, 0], p[0, 0]))), 1)
        return self.werte

    def messen(self, img: np.ndarray) -> tuple[str, bool]:
        return anweisung(self.werte_von(img))


def anweisung(w: dict) -> tuple[str, bool]:
    if "Kamera Grad" not in w:
        return "Kamera nicht messbar (Hintergrund verdeckt oder zu weit verdreht)", False
    deg = w["Kamera Grad"]
    if abs(deg) > OK_DEG:
        return f"1) KAMERA {abs(deg):.1f} Grad {'im' if deg > 0 else 'gegen den'} Uhrzeigersinn drehen (in Blickrichtung)", False
    if "Armfuss" not in w:
        return "Kamera-Drehung passt. Armfuss nicht erkannt (verdeckt? Arm in der Ruheposition?)", False
    fx, fy = w["Armfuss"]
    if max(abs(fx), abs(fy)) > OK_PX:
        t = [f"nach {'rechts' if fx > 0 else 'links'} ({abs(fx):.0f} px)"] if abs(fx) > OK_PX else []
        t += [f"nach {'unten' if fy > 0 else 'oben'} ({abs(fy):.0f} px)"] if abs(fy) > OK_PX else []
        return "2) KAMERA schwenken " + " und ".join(t), False
    if "Papier zum Arm" not in w:
        return "Kamera passt. Papier nicht messbar (Kreidefelder verdeckt?)", False
    px, py = w["Papier zum Arm"]
    if max(abs(px), abs(py)) > OK_PAPIER:
        t = [f"{abs(py):.0f} px {'zur Box hin' if py > 0 else 'von der Box weg'}"] if abs(py) > OK_PAPIER else []
        t += [f"{abs(px):.0f} px {'vom Arm weg' if px > 0 else 'zum Arm hin'}"] if abs(px) > OK_PAPIER else []
        return "Kamera passt. 3) PAPIER schieben: " + " und ".join(t), False
    return "PASST! Kamera, Arm und Papier liegen wie im Training.", True


def mittel(messungen) -> dict:  # type: ignore[no-untyped-def]
    """Median der letzten Messungen; ein Wert zaehlt nur, wenn er in mindestens der Haelfte vorkommt."""
    out = {}
    for key in ("Kamera Grad", "Armfuss", "Papier zum Arm", "Papier Grad"):
        v = [m[key] for m in messungen if key in m]
        if v and len(v) * 2 >= len(messungen):
            med = np.median(np.array(v, float), axis=0)
            out[key] = tuple(med.tolist()) if med.ndim else float(med)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", type=int, default=0)
    p.add_argument("--messen", action="store_true")
    p.add_argument("--bild", help="gespeichertes Bild statt Kamera (zum Testen)")
    args = p.parse_args()
    cfg = vision.load_config()
    ref = trainingsbild(args.ref)
    v = Vergleich(ref, [trainingsbild(args.ref + i) for i in (1, 2, 3)])  # gleiche Runde
    if args.messen or args.bild:
        img = cv2.imread(args.bild) if args.bild else vision.grab_frame(cfg, 30)
        text, _ = v.messen(img)
        print(v.werte, "->", text)
        return
    import tkinter as tk

    from PIL import Image, ImageTk

    cap = vision.open_camera(cfg)
    if not cap.isOpened():
        sys.exit("Kamera nicht verfuegbar")
    root = tk.Tk()
    root.title(f"Aufbau pruefen (Training Episode {args.ref})")
    msg = tk.StringVar(value="messe ...")
    lab = tk.Label(root, textvariable=msg, font=("TkDefaultFont", 17, "bold"), fg="white", bg="#a00000", pady=10)
    lab.pack(fill="x")
    pic = tk.Label(root)
    pic.pack()
    tk.Label(root, text="Trainingsbild und Live-Bild uebereinander: Alles, was doppelt ist, muss zusammenfallen.\n"
                        "Die Anweisung oben ist das Mittel der letzten ~3 Sekunden.").pack()
    tk.Button(root, text="Beenden", command=root.destroy).pack(fill="x")
    letzte, stand = deque(maxlen=9), {"frame": None, "ende": False}

    def messen_dauernd() -> None:  # eigener Faden, damit das Live-Bild fluessig bleibt
        while not stand["ende"]:
            frame = stand["frame"]
            if frame is not None:
                letzte.append(dict(v.werte_von(frame)))
            time.sleep(0.25)

    faden = threading.Thread(target=messen_dauernd, daemon=True)
    faden.start()

    def update() -> None:
        ok, frame = cap.read()
        if ok:
            stand["frame"] = frame
            if len(letzte) >= 3:
                text, good = anweisung(mittel(list(letzte)))
                msg.set(text)
                lab.configure(bg="#007000" if good else "#a00000")
            vis = cv2.resize(cv2.addWeighted(ref, 0.5, frame, 0.5, 0), (960, 720))
            img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
            pic.configure(image=img)
            pic.image = img  # type: ignore[attr-defined]
        root.after(15, update)

    update()
    root.mainloop()
    stand["ende"] = True
    faden.join(timeout=2)
    cap.release()


if __name__ == "__main__":
    main()
