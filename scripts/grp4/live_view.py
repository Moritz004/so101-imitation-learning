#!/usr/bin/env python
"""Kleines Live-Fenster mit den Kamerabildern waehrend der Aufnahme (Ersatz fuer das Rerun-Fenster,
das auf diesem Rechner abstuerzt). Liest die Bilder, die record_monitored.py nach /tmp/grp4_live legt."""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk

LIVE_DIR = Path("/tmp/grp4_live")
CAMS = ["top", "wrist"]

root = tk.Tk()
root.title("grp4 Kameras (live)")
labels = {}
for i, cam in enumerate(CAMS):
    tk.Label(root, text=cam, font=("TkDefaultFont", 12, "bold")).grid(row=0, column=i)
    labels[cam] = tk.Label(root, text="warte auf Aufnahme ...", width=80, height=24)
    labels[cam].grid(row=1, column=i, padx=4, pady=4)
status = tk.StringVar()
tk.Label(root, textvariable=status).grid(row=2, column=0, columnspan=2)


def update() -> None:
    newest = 0.0
    for cam in CAMS:
        f = LIVE_DIR / f"{cam}.jpg"
        try:
            newest = max(newest, f.stat().st_mtime)
            img = ImageTk.PhotoImage(Image.open(f).resize((560, 420)))
            labels[cam].configure(image=img, width=560, height=420)
            labels[cam].image = img  # type: ignore[attr-defined]
        except (FileNotFoundError, OSError):
            pass
    age = time.time() - newest if newest else None
    status.set("LIVE" if age is not None and age < 1.5 else "keine Aufnahme aktiv (Bilder vom letzten Stand)")
    root.after(100, update)


update()
root.mainloop()
