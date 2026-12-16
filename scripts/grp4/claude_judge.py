#!/usr/bin/env python
"""Claude als Schiedsrichter: prueft nach jedem Modell-Schritt anhand des Kamerabilds, ob die
Teilaufgabe geschafft ist (zusaetzlich zur HSV-Erkennung).

Einbindung:  ./run_sort.sh --model outputs/<name> --judge
Einzeltest:  python claude_judge.py <bild.jpg> "Put the green block on the green square"

Zugang (einmalig):  ant auth login   (oder ANTHROPIC_API_KEY setzen)
Jede Pruefung landet in results/judge.csv (Zeit, Aufgabe, HSV, Claude, Begruendung, Bild).
"""

from __future__ import annotations

import base64
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import anthropic
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = "claude-sonnet-5-5"
LOG = HERE / "results" / "judge.csv"

SYSTEM = """You are the success judge for a small robot arm (SO-101) in a school lab.
The table holds three flat colored target squares drawn on white paper: yellow, green and pink.
There are three blocks: a green cube, a round orange-red lid and a round yellow lid.
You get a top-down overview photo (cropped to the work area) taken after the arm tried one sub-task,
sometimes also a photo looking into the box from the gripper camera.
Decide whether the named sub-task is now completed:
- "Put the <block> block on the <color> square": the named block lies mostly on the square of the named
  color. The orange block belongs on the pink square.
- "into the box": the block of that color is inside the blue box (not on the rim, not on the table).
Judge only the named block. If the block is hidden by the arm or not visible, say so in the reason
and answer success=false unless the box photo shows it. Keep the reason to one short German sentence."""

SCHEMA = {
    "type": "object",
    "properties": {
        "success": {"type": "boolean"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "reason": {"type": "string"},
    },
    "required": ["success", "confidence", "reason"],
    "additionalProperties": False,
}

_client: anthropic.Anthropic | None = None


def _jpg_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Bild konnte nicht kodiert werden")
    return base64.standard_b64encode(buf.tobytes()).decode()


def crop_workspace(frame: np.ndarray, cfg: dict | None) -> np.ndarray:
    """Nur den Arbeitsbereich schicken (weniger Daten, keine Personen im Hintergrund)."""
    ws = (cfg or {}).get("zones", {}).get("workspace")
    if not ws:
        return frame
    x1, x2 = sorted((int(ws[0]), int(ws[2])))  # Zone kann in beliebiger Richtung gezogen sein
    y1, y2 = sorted((int(ws[1]), int(ws[3])))
    h, w = frame.shape[:2]
    m = 15
    return frame[max(0, y1 - m):min(h, y2 + m), max(0, x1 - m):min(w, x2 + m)]


def judge(task: str, frame: np.ndarray, cfg: dict | None = None, box_img: np.ndarray | None = None) -> dict | None:
    """Gibt {"success", "confidence", "reason"} zurueck oder None, wenn Claude nicht erreichbar ist."""
    global _client
    content: list[dict] = [
        {"type": "text", "text": "Overview photo after the attempt:"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                     "data": _jpg_b64(crop_workspace(frame, cfg))}},
    ]
    if box_img is not None:
        content += [
            {"type": "text", "text": "Gripper camera looking into the blue box:"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _jpg_b64(box_img)}},
        ]
    content.append({"type": "text", "text": f'Sub-task: "{task}". Is it completed?'})
    t0 = time.time()
    try:
        if _client is None:
            key_file = HERE / ".anthropic_key"  # git-ignoriert; sonst ANTHROPIC_API_KEY / ant auth login
            key = key_file.read_text().strip() if key_file.exists() and not os.environ.get("ANTHROPIC_API_KEY") else None
            _client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        resp = _client.beta.messages.create(
            model=MODEL,
            max_tokens=4000,
            system=SYSTEM,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # lehnt Claude ab, uebernimmt automatisch ein anderes Modell
        )
    except (anthropic.AuthenticationError, TypeError):  # TypeError: gar keine Zugangsdaten gefunden
        print("[Claude] Kein Zugang - einmal `ant auth login` ausfuehren oder ANTHROPIC_API_KEY setzen.")
        return None
    except anthropic.APIConnectionError:
        print("[Claude] Keine Internetverbindung - nur HSV-Pruefung.")
        return None
    except anthropic.APIStatusError as e:
        print(f"[Claude] API-Fehler {e.status_code}: {e.message}")
        return None
    if resp.stop_reason in ("refusal", "max_tokens"):
        print(f"[Claude] keine Antwort ({resp.stop_reason}) - nur HSV-Pruefung.")
        return None
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        print("[Claude] unlesbare Antwort - nur HSV-Pruefung.")
        return None
    result["seconds"] = round(time.time() - t0, 1)
    return result


def log(task: str, hsv_ok: bool | None, result: dict | None, image: Path | None) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with LOG.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "task", "hsv", "claude", "confidence", "reason", "seconds", "image"])
        w.writerow([f"{datetime.now():%Y-%m-%d_%H:%M:%S}", task,
                    "" if hsv_ok is None else int(hsv_ok),
                    "" if result is None else int(result["success"]),
                    (result or {}).get("confidence", ""), (result or {}).get("reason", ""),
                    (result or {}).get("seconds", ""), image or ""])


def decide(task: str, hsv_ok: bool, frame: np.ndarray, cfg: dict | None, image: Path | None = None) -> bool:
    """Endgueltiges Ergebnis eines Schritts: Claude entscheidet, HSV ist Rueckfallebene."""
    box_img = None
    if image is not None:
        bp = image.with_name(image.stem + "_box.jpg")
        if bp.exists():
            box_img = cv2.imread(str(bp))
    result = judge(task, frame, cfg, box_img)
    log(task, hsv_ok, result, image)
    if result is None:
        return hsv_ok
    mark = "OK" if result["success"] else "NICHT geschafft"
    print(f"[Claude] {mark} ({result['confidence']}, {result['seconds']} s): {result['reason']}")
    if result["success"] != hsv_ok:
        print(f"[Claude] HSV sagt {'OK' if hsv_ok else 'NICHT'} - Claude gilt.")
    return bool(result["success"])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    cfg = json.loads((HERE / "vision_config.json").read_text())
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit(f"Bild nicht lesbar: {sys.argv[1]}")
    print(judge(sys.argv[2], img, cfg))
