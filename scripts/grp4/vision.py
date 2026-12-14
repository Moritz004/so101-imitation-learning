#!/usr/bin/env python
"""HSV-Bilderkennung fuer die Turm-Aufgabe (Uebersichtskamera).

Erkennt:
  * den blauen Kasten (groesster blauer Fleck -> Kasten-Bereich, findet ihn also auch, wenn er verschoben wird)
  * die farbigen Kloetze (gruen, orange, gelb) und wo sie liegen:
      box        im Kasten (mit "frei" = liegt oben / nicht verdeckt)
      tower      in der Turm-Zone (Reihenfolge von unten nach oben ueber die Bildhoehe)
      square_<c> auf einer Farbflaeche des Blatts
      elsewhere  sonst irgendwo sichtbar
      None       nicht sichtbar (verdeckt)

Unterbefehle:
    python vision.py calibrate        GUI: Farben, Zonen und Referenzflaechen einstellen
    python vision.py detect [--save]  Einmal aufnehmen und die Szene ausgeben

Die Kamera darf dabei nicht von lerobot-record/-rollout belegt sein.

Dynamische Anpassung an Licht und Farbe (damit die Kalibrierung ueber mehrere Tage haelt):
  1. Licht-Ausgleich: Beim Speichern merkt sich die GUI die Farbe einer Referenz-Zone ("white": ein Stueck
     weisses Papier im Bild; ohne sie die Zone "workspace"). Vor jeder Erkennung wird das Bild pro
     Farbkanal so verstaerkt, dass diese Zone wieder gleich aussieht wie bei der Kalibrierung
     (gleicht Helligkeit UND Farbstich aus, z. B. Tageslicht vs. Neonlicht).
  2. Hue-Nachfuehrung: Wird ein Klotz sicher erkannt, wird sein Farbbereich langsam zur tatsaechlich
     gemessenen Farbe verschoben (hoechstens "adapt_hue" Stufen, Std. 3; 0 = aus). Gilt nur fuer
     den laufenden Prozess, die gespeicherte Kalibrierung bleibt unveraendert.
  3. Ueberlappen sich zwei Farbbereiche (z. B. orange/gelb), wird in der Mitte getrennt, damit ein
     Pixel nie zu zwei Farben zaehlt.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "vision_config.json"

# Kloetze. Der erste ist die Basis des Turms. (Schwarz wurde entfernt: wird nicht zuverlaessig erkannt.)
BLOCKS = ["green", "orange", "yellow"]

DEFAULTS: dict = {
    # Uebersichtskamera (die Shell-Skripte uebergeben TOP_CAM aus config.sh)
    "camera": "/dev/top_camera",
    "width": 640,
    "height": 480,
    "min_area": 250,  # kleinere Flecken werden ignoriert (Rauschen, Kanten)
    "present_ratio": 0.4,  # im Turm / auf Flaeche: Klotz zaehlt ab 40 % seiner Referenzflaeche
    "free_ratio": 0.75,  # im Kasten: Klotz gilt als "frei" (oben) ab 75 % seiner Referenzflaeche
    "box_color": "blue",
    # [hmin, hmax, smin, smax, vmin, vmax], OpenCV-HSV (H 0..179). hmin > hmax = Hue ueber 0 hinweg
    "colors": {
        "green": [40, 85, 90, 255, 50, 255],
        "orange": [4, 17, 130, 255, 120, 255],
        "yellow": [20, 35, 110, 255, 120, 255],
        "blue": [95, 130, 120, 255, 40, 255],
    },
    # Sichtbare Pixelflaeche eines einzelnen, unverdeckten Klotzes (in der GUI setzen)
    "ref_area": {},
    # Rechtecke [x0, y0, x1, y1]: workspace, tower, square_green, square_orange, ... und optional box.
    # workspace: alles ausserhalb wird ignoriert (Hintergrund, Personen, Stuehle ...)
    "zones": {},
}

DRAW = {
    "black": (80, 80, 80),
    "green": (0, 200, 0),
    "orange": (0, 140, 255),
    "yellow": (0, 230, 230),
    "blue": (255, 80, 0),
}


# --------------------------------------------------------------------------- config / camera


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if path.exists():
        saved = json.loads(path.read_text())
        for key in ("colors", "ref_area", "zones"):
            cfg[key].update(saved.pop(key, {}))
        cfg.update(saved)
    return cfg


def save_config(cfg: dict, path: Path = DEFAULT_CONFIG) -> None:
    path.write_text(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, indent=2))
    print(f"Gespeichert: {path}")


def open_camera(cfg: dict) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(cfg["camera"], cv2.CAP_V4L2)
    if not cap.isOpened():
        sys.exit(f"Kamera {cfg['camera']} laesst sich nicht oeffnen (belegt oder nicht angeschlossen?)")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
    return cap


def grab_frame(cfg: dict, warmup: int = 15) -> np.ndarray:
    """Ein Bild aufnehmen; die ersten Frames verwerfen (Belichtung regelt sich ein)."""
    cap = open_camera(cfg)
    frame = None
    for _ in range(warmup):
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    if frame is None:
        sys.exit("Kein Bild von der Kamera erhalten.")
    return frame


# --------------------------------------------------------------------------- Licht + Farbe nachfuehren

LIGHT_GAIN = (0.6, 1.7)  # staerker wird nicht korrigiert (sonst eher Kamera/Licht pruefen)
ADAPT_RATE = 0.3  # wie schnell die Hue-Nachfuehrung folgt (pro Erkennung)
_hue_shift: dict[str, float] = {}  # Farbe -> aktuelle Verschiebung (nur dieser Prozess)


def light_zone(cfg: dict) -> list[int] | None:
    zones = cfg.get("zones", {})
    return zones.get("white") or zones.get("workspace")


def light_reference(frame: np.ndarray, cfg: dict) -> list[float] | None:
    """Mittlere Farbe (Median, BGR) der Referenz-Zone."""
    zone = light_zone(cfg)
    if not zone:
        return None
    x0, x1 = sorted((zone[0], zone[2]))
    y0, y1 = sorted((zone[1], zone[3]))
    patch = frame[y0:y1, x0:x1].reshape(-1, 3)
    return [float(v) for v in np.median(patch, axis=0)] if len(patch) else None


def normalize_light(frame: np.ndarray, cfg: dict) -> np.ndarray:
    ref = cfg.get("white_ref")
    cur = light_reference(frame, cfg) if ref else None
    if not ref or not cur:
        return frame
    gain = np.clip(np.array(ref) / np.maximum(np.array(cur), 1.0), *LIGHT_GAIN)
    cfg["_light_gain"] = [round(float(g), 2) for g in gain]
    return np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def effective_ranges(cfg: dict) -> dict[str, list[int]]:
    """Kalibrierte Bereiche + Hue-Nachfuehrung, ueberlappende Hue-Bereiche in der Mitte getrennt."""
    out = {}
    for c, rng in cfg["colors"].items():
        r = list(rng)
        d = int(round(_hue_shift.get(c, 0.0)))
        if d and r[0] <= r[1]:
            r[0], r[1] = max(r[0] + d, 0), min(r[1] + d, 179)
        out[c] = r
    names = [c for c in out if out[c][0] <= out[c][1]]
    for a in names:
        for b in names:
            ra, rb = out[a], out[b]
            if a < b and ra[0] <= rb[1] and rb[0] <= ra[1]:  # Hue ueberlappt
                lo, hi = (ra, rb) if ra[0] + ra[1] <= rb[0] + rb[1] else (rb, ra)
                if hi[0] <= lo[1]:
                    mid = (hi[0] + lo[1]) // 2
                    lo[1], hi[0] = mid, mid + 1
    return out


def adapt_hue(hsv: np.ndarray, color: str, blob: "Blob", rng: list[int], cfg: dict) -> None:
    limit = cfg.get("adapt_hue", 3)
    calib = cfg["colors"][color]
    if not limit or calib[0] > calib[1]:  # aus, oder Bereich ueber 0 hinweg (rot)
        return
    x, y, w, h = blob.bbox
    roi = hsv[y : y + h, x : x + w]
    mask = color_mask(roi, rng, 1) > 0
    if mask.sum() < 30:
        return
    measured = float(np.median(roi[..., 0][mask]))
    target = measured - (calib[0] + calib[1]) / 2
    shift = _hue_shift.get(color, 0.0)
    _hue_shift[color] = float(np.clip(shift + ADAPT_RATE * (target - shift), -limit, limit))


# --------------------------------------------------------------------------- detection


@dataclass
class Blob:
    color: str
    area: int  # Anzahl Masken-Pixel (nicht die umschlossene Flaeche -> gezeichnete Umrandungen bleiben klein)
    center: tuple[int, int]
    bbox: tuple[int, int, int, int]  # x, y, w, h


def in_rect(point: tuple[int, int], rect: list[int] | tuple[int, ...] | None, pad: int = 0) -> bool:
    if rect is None:
        return False
    x0, y0, x1, y1 = rect
    x, y = point
    return min(x0, x1) - pad <= x <= max(x0, x1) + pad and min(y0, y1) - pad <= y <= max(y0, y1) + pad


def color_mask(hsv: np.ndarray, rng: list[int], open_px: int = 5) -> np.ndarray:
    """open_px: alles, was duenner ist (z. B. Klebeband-Linien), wird entfernt."""
    hmin, hmax, smin, smax, vmin, vmax = rng
    if hmin <= hmax:
        mask = cv2.inRange(hsv, (hmin, smin, vmin), (hmax, smax, vmax))
    else:
        mask = cv2.inRange(hsv, (hmin, smin, vmin), (179, smax, vmax)) | cv2.inRange(
            hsv, (0, smin, vmin), (hmax, smax, vmax)
        )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_px, open_px), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def find_blobs(
    hsv: np.ndarray, color: str, rng: list[int], min_area: int, workspace: list[int] | None = None, open_px: int = 5
) -> list[Blob]:
    n, _, stats, centroids = cv2.connectedComponentsWithStats(color_mask(hsv, rng, open_px))
    blobs = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        center = (int(centroids[i][0]), int(centroids[i][1]))
        if area >= min_area and (workspace is None or in_rect(center, workspace)):
            blobs.append(Blob(color, area, center, (x, y, w, h)))
    return sorted(blobs, key=lambda b: -b.area)


@dataclass
class Scene:
    cfg: dict
    box: list[int] | None = None  # [x0, y0, x1, y1]
    blobs: dict[str, list[Blob]] = field(default_factory=dict)
    location: dict[str, str | None] = field(default_factory=dict)
    free: dict[str, bool] = field(default_factory=dict)  # nur fuer Kloetze im Kasten
    free_score: dict[str, float] = field(default_factory=dict)
    tower: list[str] = field(default_factory=list)  # von unten nach oben

    def ref(self, color: str) -> float:
        return float(self.cfg["ref_area"].get(color) or 0)

    def seen(self, color: str) -> bool:
        """Sichtbar und greifbar (im Kasten nur, wenn frei/oben)."""
        loc = self.location.get(color)
        return loc is not None and (loc != "box" or self.free.get(color, False))

    def summary(self) -> dict:
        return {
            "box_found": self.box is not None,
            "tower": self.tower,
            "location": self.location,
            "free_in_box": [c for c in BLOCKS if self.location.get(c) == "box" and self.free.get(c)],
        }


def observe(frame: np.ndarray, cfg: dict) -> Scene:
    frame = normalize_light(frame, cfg)
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    ranges = effective_ranges(cfg)
    scene = Scene(cfg)
    zones = cfg["zones"]
    ws = zones.get("workspace")

    # Greifer-Kamera von oben (look.py): das ganze Bild ist die Box
    if cfg.get("mode") == "wrist":
        h, w = frame.shape[:2]
        scene.box = [0, 0, w - 1, h - 1]
        box_blobs = []
    # Blauer Kasten: groesster blauer Fleck, sonst die gezeichnete Zone "box"
    else:
        box_blobs = find_blobs(hsv, cfg["box_color"], ranges[cfg["box_color"]], cfg["min_area"] * 4, ws)
    if scene.box is not None:
        pass
    elif box_blobs:
        x, y, w, h = box_blobs[0].bbox
        scene.box = [x, y, x + w, y + h]
    elif zones.get("box"):
        scene.box = zones["box"]

    box_blob: dict[str, Blob] = {}
    tower_blob: dict[str, Blob] = {}
    for color in BLOCKS:
        if color not in cfg["colors"]:
            continue
        # open_px_colors: eigene Feinheit pro Farbe (kleine Kloetze verschwinden sonst beim Entfernen duenner Striche)
        open_px = cfg.get("open_px_colors", {}).get(color, cfg.get("open_px", 5))
        blobs = find_blobs(hsv, color, ranges[color], cfg["min_area"], ws, open_px)
        scene.blobs[color] = blobs
        ref = scene.ref(color)
        present = max(cfg["min_area"], cfg["present_ratio"] * ref)
        if blobs and blobs[0].area >= present and not cfg.get("_calibrating"):
            adapt_hue(hsv, color, blobs[0], ranges[color], cfg)

        def biggest(pred, blobs=blobs):  # groesster Fleck, der pred erfuellt
            return next((b for b in blobs if pred(b)), None)

        # Im Turm verdeckt der obere Klotz den unteren teilweise (Kamera schaut schraeg) -> dort
        # reicht schon ein kleiner sichtbarer Rest (Anteil tower_ratio der Referenzflaeche).
        if cfg.get("table_mode") and cfg.get("mode") != "wrist":
            # Sortier-Aufgabe: Uebersicht sucht Kloetze, die noch irgendwo auf dem Tisch liegen.
            # Die eigene Farbflaeche (Kreide!) und die Box werden ausgeblendet - dort weiss es der Planer bzw. die
            # Greifer-Kamera. Auf einer FREMDEN Farbflaeche zaehlt der Klotz als "table" (= noch nicht einsortiert).
            own = zones.get(f"square_{color}")
            on_table = biggest(lambda b: b.area >= present and not in_rect(b.center, scene.box, pad=5)
                               and not in_rect(b.center, own, pad=4))
            scene.location[color] = "table" if on_table else None
            continue

        in_tower = None
        if zones.get("tower"):
            t_min = max(cfg.get("tower_min_area", 50), cfg.get("tower_ratio", 0.15) * ref)
            t_blobs = find_blobs(hsv, color, ranges[color], int(t_min), zones["tower"], cfg.get("open_px", 5))
            in_tower = t_blobs[0] if t_blobs else None
            if in_tower is not None:
                tower_blob[color] = in_tower
                if in_tower not in blobs:
                    blobs.append(in_tower)
        on_square = {
            name: biggest(lambda b, r=rect: b.area >= present and in_rect(b.center, r))
            for name, rect in zones.items()
            if name.startswith("square_")
        }
        on_square = {k: v for k, v in on_square.items() if v is not None}
        in_box = biggest(lambda b: in_rect(b.center, scene.box, pad=5) and not in_rect(b.center, zones.get("tower")))
        elsewhere = biggest(lambda b: b.area >= present)

        if in_tower:
            scene.location[color] = "tower"
        elif cfg.get("tower_only", True) and cfg.get("mode") != "wrist":
            # Uebersichtskamera schaut NUR auf den Turm-Platz (Farbflaechen/Kreide werden ignoriert).
            # Wo die anderen Kloetze sind, weiss der Planer (Box: Greifer-Kamera, weggelegt: Gedaechtnis).
            scene.location[color] = None
        elif on_square:
            # eigene Farbflaeche bevorzugen
            scene.location[color] = f"square_{color}" if f"square_{color}" in on_square else next(iter(on_square))
        elif in_box:
            scene.location[color] = "box"
            score = in_box.area / ref if ref else 1.0
            scene.free_score[color] = score
            scene.free[color] = score >= cfg["free_ratio"]
            box_blob[color] = in_box
        elif elsewhere:
            scene.location[color] = "elsewhere"
        else:
            scene.location[color] = None

    # Ueberlappen / beruehren sich zwei Kloetze in der Box, liegt der GROESSER wirkende oben
    # (naeher an der Kamera, besonders von oben), der andere gilt als verdeckt.
    pad = 6
    for a in box_blob:
        for b in box_blob:
            if a >= b:
                continue
            (ax, ay, aw, ah), (bx, by, bw, bh) = box_blob[a].bbox, box_blob[b].bbox
            touching = ax - pad < bx + bw and bx - pad < ax + aw and ay - pad < by + bh and by - pad < ay + ah
            if touching:
                lower = a if scene.free_score.get(a, 0) < scene.free_score.get(b, 0) else b
                scene.free[lower] = False

    # Turm-Reihenfolge: groesster Fleck pro Farbe in der Turm-Zone, unten (grosses y) zuerst
    tower_blobs = [tower_blob[c] for c in BLOCKS if scene.location.get(c) == "tower"]
    scene.tower = [b.color for b in sorted(tower_blobs, key=lambda b: -b.center[1])]
    return scene


def draw(frame: np.ndarray, scene: Scene, text: str | None = None) -> np.ndarray:
    img = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for name, (x0, y0, x1, y1) in scene.cfg["zones"].items():
        col = DRAW.get(name.removeprefix("square_"), (255, 255, 255))
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 1)
        cv2.putText(img, name, (min(x0, x1) + 2, min(y0, y1) + 12), font, 0.4, col, 1)
    if scene.box:
        x0, y0, x1, y1 = scene.box
        cv2.rectangle(img, (x0, y0), (x1, y1), DRAW["blue"], 2)
        cv2.putText(img, "BOX", (x0 + 2, y1 - 4), font, 0.5, DRAW["blue"], 1)
    for color, blobs in scene.blobs.items():
        col = DRAW.get(color, (255, 255, 255))
        for b in blobs:
            x, y, w, h = b.bbox
            cv2.rectangle(img, (x, y), (x + w, y + h), col, 1)
            label = f"{color} {b.area}"
            if scene.location.get(color) == "box" and b is blobs[0]:
                label += " frei" if scene.free.get(color) else " verdeckt"
            cv2.putText(img, label, (x, max(y - 3, 10)), font, 0.4, col, 1)
    lines = [f"Turm: {' > '.join(scene.tower) or '-'}"] + ([text] if text else [])
    for i, line in enumerate(lines):
        cv2.putText(img, line, (5, img.shape[0] - 8 - 16 * i), font, 0.5, (255, 255, 255), 2)
        cv2.putText(img, line, (5, img.shape[0] - 8 - 16 * i), font, 0.5, (0, 0, 0), 1)
    return img


# --------------------------------------------------------------------------- GUI


def calibrate(cfg: dict, path: Path) -> None:
    import tkinter as tk
    from tkinter import ttk

    from PIL import Image, ImageTk

    cap = open_camera(cfg)
    cfg["_calibrating"] = True  # keine Hue-Nachfuehrung, solange die Regler gelten
    root = tk.Tk()
    root.title("HSV-Kalibrierung grp4 (Turm)")

    left = ttk.Frame(root)
    left.grid(row=0, column=0, padx=5, pady=5)
    right = ttk.Frame(root)
    right.grid(row=0, column=1, sticky="n", padx=5, pady=5)
    guide = ttk.Frame(root, width=300)
    guide.grid(row=0, column=2, sticky="n", padx=8, pady=5)
    ttk.Label(guide, text="ANLEITUNG", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
    step_var = tk.StringVar()
    tk.Label(guide, textvariable=step_var, wraplength=290, justify="left", bg="#fff6c8", padx=6, pady=6,
             font=("TkDefaultFont", 11)).pack(fill="x", pady=(2, 8))
    check_var = tk.StringVar()
    ttk.Label(guide, textvariable=check_var, font=("TkFixedFont", 10), justify="left").pack(anchor="w")
    cfg.setdefault("colors_ok", [])

    img_label = ttk.Label(left)
    img_label.pack()
    mask_label = ttk.Label(left)
    mask_label.pack(pady=4)
    info = tk.StringVar()
    ttk.Label(left, textvariable=info, font=("TkFixedFont", 9), wraplength=640).pack(anchor="w")

    color_var = tk.StringVar(value=BLOCKS[0])
    ttk.Label(right, text="Farbe:").pack(anchor="w")
    ttk.Combobox(right, textvariable=color_var, values=list(cfg["colors"]), state="readonly").pack(fill="x")

    labels = ["H min", "H max", "S min", "S max", "V min", "V max"]
    maxima = [179, 179, 255, 255, 255, 255]
    slider_vars = [tk.IntVar() for _ in labels]
    for lab, mx, var in zip(labels, maxima, slider_vars, strict=True):
        tk.Scale(right, label=lab, from_=0, to=mx, orient="horizontal", variable=var, length=260).pack()
    min_area_var = tk.IntVar(value=cfg["min_area"])
    tk.Scale(right, label="min. Flaeche", from_=0, to=3000, orient="horizontal", variable=min_area_var, length=260).pack()

    loading = {"active": False}

    def load_sliders(*_: object) -> None:
        loading["active"] = True
        for var, val in zip(slider_vars, cfg["colors"][color_var.get()], strict=True):
            var.set(val)
        loading["active"] = False

    def store_sliders(*_: object) -> None:
        if not loading["active"]:
            cfg["colors"][color_var.get()] = [v.get() for v in slider_vars]

    color_var.trace_add("write", load_sliders)
    for v in slider_vars:
        v.trace_add("write", store_sliders)
    load_sliders()

    state: dict = {"frame": None, "scene": None, "drag": None}

    ref_msg = tk.StringVar()

    wrist_cam = cfg.get("mode") == "wrist"
    ref_place = "in der Box" if wrist_cam else "auf dem Turm-Platz"

    def set_ref() -> None:
        scene = state["scene"]
        c = color_var.get()
        # Greifer-Kamera: Klotz in der Box (= ganzes Bild). Uebersicht: Klotz frei auf dem Turm-Platz.
        area = scene.box if wrist_cam and scene else cfg["zones"].get("tower")
        if scene is None or area is None:
            ref_msg.set("Zuerst die Zone 'tower' ziehen." if not wrist_cam else "Kein Bild.")
            return
        found = [b for b in scene.blobs.get(c, []) if in_rect(b.center, area, pad=5)]
        if not found:
            hint = "Liegt der Turm-Platz innerhalb von 'workspace'? Sonst: " if not wrist_cam else ""
            ref_msg.set(f"Kein {c}-Fleck {ref_place} gefunden.\n{hint}Regler / 'min. Flaeche' anpassen.")
            return
        cfg["ref_area"][c] = found[0].area
        ref_msg.set(f"Referenzflaeche {c} = {found[0].area} px  (gesetzt)")
        print(f"Referenzflaeche {c} = {found[0].area} px")

    ttk.Button(right, text=f"Referenzflaeche = Klotz {ref_place}", command=set_ref).pack(fill="x", pady=(4, 0))
    ttk.Label(right, text=f"(Klotz einzeln, frei {ref_place})").pack(anchor="w")
    ttk.Label(right, textvariable=ref_msg, foreground="#a00000", wraplength=260).pack(anchor="w")

    def color_ok() -> None:
        if color_var.get() not in cfg["colors_ok"]:
            cfg["colors_ok"].append(color_var.get())

    ttk.Button(right, text="Diese Farbe ist ok", command=color_ok).pack(fill="x", pady=(4, 0))

    ttk.Label(right, text="\nZone zeichnen (linke Maustaste ziehen):").pack(anchor="w")
    zone_var = tk.StringVar(value="workspace")
    zone_names = (["workspace", "tower"] + [f"square_{c}" for c in BLOCKS] + ["box (nur falls blau nicht erkannt)"]
                  + ["white (weisses Papier fuer Licht-Ausgleich)"])
    ttk.Combobox(right, textvariable=zone_var, values=zone_names, state="readonly").pack(fill="x")

    def del_zone() -> None:
        cfg["zones"].pop(zone_var.get().split()[0], None)

    ttk.Button(right, text="Zone loeschen", command=del_zone).pack(fill="x", pady=2)
    ttk.Label(right, text="Rechtsklick ins Bild: HSV-Bereich der\naktuellen Farbe aus dem Pixel uebernehmen").pack(
        anchor="w", pady=(6, 0)
    )

    def on_press(e: tk.Event) -> None:
        state["drag"] = (e.x, e.y)

    def on_drag(e: tk.Event) -> None:
        if state["drag"]:
            x0, y0 = state["drag"]
            cfg["zones"][zone_var.get().split()[0]] = [x0, y0, e.x, e.y]

    def on_release(e: tk.Event) -> None:
        on_drag(e)
        state["drag"] = None

    def on_sample(e: tk.Event) -> None:
        if state["frame"] is None:
            return
        hsv = cv2.cvtColor(normalize_light(state["frame"], cfg), cv2.COLOR_BGR2HSV)
        patch = hsv[max(e.y - 3, 0) : e.y + 4, max(e.x - 3, 0) : e.x + 4].reshape(-1, 3)
        h, s, v = (int(x) for x in np.median(patch, axis=0))
        if color_var.get() == "black":
            rng = [0, 179, 0, 255, 0, min(v + 30, 255)]
        else:
            rng = [(h - 8) % 180, (h + 8) % 180, max(s - 70, 0), 255, max(v - 80, 0), 255]
        cfg["colors"][color_var.get()] = rng
        load_sliders()
        print(f"Pixel ({e.x},{e.y}) HSV={h},{s},{v} -> {color_var.get()} {rng}")

    img_label.bind("<ButtonPress-1>", on_press)
    img_label.bind("<B1-Motion>", on_drag)
    img_label.bind("<ButtonRelease-1>", on_release)
    img_label.bind("<ButtonPress-3>", on_sample)

    def on_save() -> None:
        cfg["min_area"] = min_area_var.get()
        save_config(cfg, path)
        state["saved"] = True

    ttk.Button(right, text="Speichern", command=on_save).pack(fill="x", pady=(12, 2))
    ttk.Button(right, text="Beenden", command=root.destroy).pack(fill="x")

    wrist_mode = cfg.get("mode") == "wrist"
    if wrist_mode:
        root.title("Farb-Kalibrierung GREIFER-KAMERA (Box von oben)")
    zone_order = [] if wrist_mode else ["workspace", "tower"] + (
        [] if cfg.get("tower_only", True) else [f"square_{c}" for c in BLOCKS]
    )
    color_order = list(BLOCKS) if wrist_mode else ["blue", *BLOCKS]
    zone_text = {
        "workspace": "den ganzen Tischbereich mit Kasten, Blatt und Turmplatz. Raum, Fenster und Personen "
        "muessen DRAUSSEN bleiben.",
        "tower": "die Stelle, an der der Turm gebaut wird. Hoch genug fuer 3 Kloetze uebereinander.",
    }
    color_text = {
        "blue": "den blauen Kasten",
        "black": "den schwarzen Klotz",
        "green": "den gruenen Klotz",
        "orange": "den orangen Klotz",
        "yellow": "den gelben Klotz",
    }
    state.setdefault("step", None)
    state.setdefault("saved", False)

    def update_guide(scene: Scene) -> None:
        missing_zones = [z for z in zone_order if z not in cfg["zones"]]
        missing_colors = [c for c in color_order if c not in cfg["colors_ok"]]
        missing_refs = [c for c in BLOCKS if not cfg["ref_area"].get(c)]

        if missing_zones:
            z = missing_zones[0]
            key, total = ("zone", z), len(zone_order)
            n = total - len(missing_zones) + 1
            what = zone_text.get(z, f"die {z.removeprefix('square_')}e Farbflaeche auf dem Blatt (nur die Flaeche).")
            text = (f"SCHRITT 1 - Zonen ({n}/{total})\n\nZone '{z}' ist ausgewaehlt.\n"
                    f"Mit gedrueckter LINKER Maustaste ein Rechteck ins Kamerabild ziehen um\n{what}\n\n"
                    "Falsch gezogen? Einfach nochmal ziehen.")
            if state["step"] != key:
                zone_var.set(z)
        elif missing_colors:
            c = missing_colors[0]
            key = ("color", c)
            n_colors = len(color_order)
            n = n_colors - len(missing_colors) + 1
            found = len(scene.blobs.get(c, [])) if c != "blue" else int(scene.box is not None)
            text = (f"SCHRITT 2 - Farben ({n}/{n_colors})\n\nFarbe '{c}' ist ausgewaehlt.\n"
                    f"1. RECHTSKLICK im Kamerabild auf {color_text[c]}.\n"
                    "2. Unten in der Masken-Vorschau pruefen: Es darf NUR "
                    f"{color_text[c].split(' ', 1)[1]} zu sehen sein.\n"
                    "   Zu viel sichtbar -> Regler enger (S min / V min hoeher).\n"
                    "   Teile fehlen -> Regler weiter.\n"
                    "3. Passt es: Knopf 'Diese Farbe ist ok'.\n\n"
                    f"Gerade erkannt: {found} Fleck(en)")
            if c in ("orange", "yellow"):
                text += "\n\nWichtig: orange darf in der gelben Maske NICHT auftauchen und umgekehrt."
            if state["step"] != key:
                color_var.set(c)
        elif missing_refs:
            c = missing_refs[0]
            key = ("ref", c)
            n = len(BLOCKS) - len(missing_refs) + 1
            name = {"green": "gruenen", "orange": "orangen", "yellow": "gelben"}.get(c, c)
            if wrist_cam:
                where = "in die blaue Box legen (unverdeckt, er liegt dann allein in der Box)"
                why = "Daran erkennt das Programm, ob ein Klotz in der Box frei oben liegt oder verdeckt ist."
            else:
                where = "auf den Turm-Platz stellen (allein, frei, nicht auf eine Farbflaeche)"
                why = ("Daran unterscheidet das Programm eine leere Farbflaeche von einer, auf der ein Klotz "
                       "steht, und erkennt die Kloetze im Turm.")
            text = (f"SCHRITT 3 - Referenzflaechen ({n}/{len(BLOCKS)})\n\n"
                    f"1. Den {name} Klotz {where}.\n"
                    f"2. Farbe '{c}' ist ausgewaehlt.\n"
                    f"3. Knopf 'Referenzflaeche = Klotz {ref_place}'.\n\n{why}")
            if state["step"] != key:
                color_var.set(c)
        elif not state["saved"]:
            key = ("save", None)
            text = "SCHRITT 4 - Speichern\n\nAlles eingestellt. Jetzt den Knopf 'Speichern' druecken."
        else:
            key = ("done", None)
            text = ("FERTIG!\n\nGespeichert in vision_config.json.\nFenster mit 'Beenden' schliessen und testen:\n"
                    "  python tower.py plan\n\nSpaeter etwas aendern? Einfach anpassen und nochmal speichern.")
        if key != state["step"] and key[0] != "done":
            state["saved"] = False if key[0] != "save" else state["saved"]
        state["step"] = key
        step_var.set(text)

        mark = lambda ok: "[x]" if ok else "[ ]"  # noqa: E731
        lines = ["Zonen:"] + [f" {mark(z in cfg['zones'])} {z}" for z in zone_order]
        lines += ["Farben:"] + [f" {mark(c in cfg['colors_ok'])} {c}" for c in color_order]
        lines += ["Referenzflaechen:"] + [f" {mark(bool(cfg['ref_area'].get(c)))} {c}" for c in BLOCKS]
        lines += [f" {mark(state['saved'])} gespeichert"]
        ws = cfg["zones"].get("workspace")
        if ws:
            def inside(r: list[int]) -> bool:
                return all(in_rect(pt, ws, pad=3) for pt in ((r[0], r[1]), (r[2], r[3])))
            outside = [z for z, r in cfg["zones"].items() if z != "workspace" and not inside(r)]
            if outside:
                lines += ["", "ACHTUNG: ausserhalb von", "'workspace' (wird ignoriert):"] + [f"  - {z}" for z in outside]
                lines += ["-> workspace groesser ziehen!"]
        check_var.set("\n".join(lines))

    def update() -> None:
        ok, frame = cap.read()
        if ok:
            state["frame"] = frame
            cfg["min_area"] = min_area_var.get()
            # Beim Kalibrieren ist das aktuelle Licht die Referenz -> Ausgleich = 1, gespeichert wird es mit
            cfg["white_ref"] = light_reference(frame, cfg)
            scene = observe(frame, cfg)
            state["scene"] = scene
            vis = cv2.cvtColor(draw(frame, scene), cv2.COLOR_BGR2RGB)
            tk_img = ImageTk.PhotoImage(Image.fromarray(vis))
            img_label.configure(image=tk_img)
            img_label.image = tk_img  # type: ignore[attr-defined]

            hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
            mask = color_mask(hsv, effective_ranges(cfg)[color_var.get()], cfg.get("open_px", 5))
            masked = cv2.cvtColor(cv2.bitwise_and(frame, frame, mask=mask), cv2.COLOR_BGR2RGB)
            tk_mask = ImageTk.PhotoImage(Image.fromarray(cv2.resize(masked, (frame.shape[1] // 2, frame.shape[0] // 2))))
            mask_label.configure(image=tk_mask)
            mask_label.image = tk_mask  # type: ignore[attr-defined]

            refs = {c: cfg["ref_area"].get(c) for c in BLOCKS}
            info.set(f"{json.dumps(scene.summary())}\nReferenzflaechen: {refs}")
            update_guide(scene)
        root.after(50, update)

    update()
    root.mainloop()
    cap.release()


# --------------------------------------------------------------------------- CLI


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--camera", help="Kamera-Pfad (ueberschreibt die Konfiguration)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibrate")
    d = sub.add_parser("detect")
    d.add_argument("--save", type=Path, help="Annotiertes Bild speichern")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.camera:
        cfg["camera"] = args.camera
    if args.cmd == "calibrate":
        calibrate(cfg, args.config)
        return

    frame = grab_frame(cfg)
    scene = observe(frame, cfg)
    print(json.dumps(scene.summary(), indent=2))
    print(f"Licht-Ausgleich (B,G,R): {cfg.get('_light_gain', 'aus - zuerst in der GUI speichern')}")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.save), draw(frame, scene))
        print(f"Bild: {args.save}")


if __name__ == "__main__":
    main()
