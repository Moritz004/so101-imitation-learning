#!/usr/bin/env python
"""Sortier-Aufgabe: Kloetze liegen verstreut auf dem Tisch -> jeder auf seine Farbflaeche.

  SORTIEREN   jeder Klotz, der noch auf dem Tisch liegt, kommt auf die Flaeche seiner Farbe
  VERSTAUEN   nur mit MIT_BOX=1: danach jeder Klotz von seiner Flaeche in die Box (alte Aufgabe bis 14.12.)

Teilaufgaben (Task-Texte):
  Put the <farbe> block on the <farbe> square   (orange -> pink square)
  Put the <farbe> block into the box        (nur mit MIT_BOX=1)

Wer prueft was:
  Uebersichtskamera  welche Kloetze noch auf dem Tisch liegen (Farbflaechen und Box werden ausgeblendet,
                     wegen der Kreide)
  Gedaechtnis        welche Kloetze auf ihre Flaeche gelegt wurden
  Greifer-Kamera     ob ein Klotz in der Box liegt (Arm faehrt nach dem Verstauen kurz ueber die Box)

Nutzt dieselbe Aufnahme-/Auswerte-Maschinerie wie tower.py:
    python sort.py plan | record | run ...      (normalerweise ueber record_sort.sh / run_sort.sh)
"""

from __future__ import annotations

import argparse
import os
import sys

import look as box_look
import tower
from tower import BLOCKS, Scene, State, Step
from vision import load_config


# Neustart 14.12.: nur noch auf die Farbflaechen, ohne Box. MIT_BOX=1 schaltet die alte Aufgabe wieder ein.
MIT_BOX = os.environ.get("MIT_BOX") == "1"


# Farbe des Zielfelds, wenn sie nicht die des Klotzes ist (neues Blatt: Orange gehoert auf Pink)
FIELD = {} if MIT_BOX else {"orange": "pink"}


def task_square(color: str) -> str:
    return f"Put the {color} block on the {FIELD.get(color, color)} square"


def task_box(color: str) -> str:
    return f"Put the {color} block into the box"


# Reihenfolge beim Greifen (ohne Box). Aendern mit --order orange,yellow,green (wird in main() gelesen).
ORDER = list(BLOCKS)


def order_from_argv(argv: list[str]) -> list[str]:
    """--order a,b,c bzw. --order=a,b,c aus argv nehmen (tower.py kennt die Option nicht)."""
    for i, a in enumerate(argv):
        if a == "--order" or a.startswith("--order="):
            value = a.split("=", 1)[1] if "=" in a else (argv[i + 1] if i + 1 < len(argv) else "")
            del argv[i : i + (1 if "=" in a else 2)]
            order = [c.strip().lower() for c in value.split(",") if c.strip()]
            if sorted(order) != sorted(BLOCKS):
                sys.exit(f"--order braucht jede Farbe genau einmal: {','.join(BLOCKS)} (bekommen: {value!r})")
            return order
    return list(BLOCKS)


TASKS = [task_square(c) for c in BLOCKS] + ([task_box(c) for c in BLOCKS] if MIT_BOX else [])


def _task(self: Step) -> str | None:
    if self.kind != "move" or self.color is None:
        return None
    return task_box(self.color) if self.target == "box" else task_square(self.color)


def _describe(self: Step) -> str:
    if self.kind == "move":
        return f"{self.task}   ({self.reason})" if self.reason else str(self.task)
    done = "Fertig, alle Kloetze in der Box" if MIT_BOX else "Fertig, alle Kloetze auf ihren Flaechen"
    return {"done": done}.get(self.kind, f"Hilfe noetig: {self.reason}")


def plan_felder(scene: Scene, state: State) -> Step:
    """Ohne Box: fertig, wenn jeder Klotz auf seiner Flaeche abgelegt wurde. Die Flaechen selbst sieht die
    Kamera nicht (Kreide) -> ein Klotz, der nirgends zu sehen ist und den niemand abgelegt hat, fehlt."""
    loc = scene.location
    for c in BLOCKS:
        if c in state.confirmed or (loc.get(c) is None and c in state.aside):
            loc[c] = f"square_{c}"
        elif loc.get(c) == "table":
            state.aside.discard(c)
    state.order = list(ORDER)
    for c in ORDER:
        if loc.get(c) == "table":
            return Step("move", c, "square", "liegt auf dem Tisch")
    missing = [c for c in BLOCKS if loc.get(c) != f"square_{c}"]
    if missing:
        return Step("help", reason=f"{missing[0]} ist nicht zu sehen (Kamera verschoben? Klotz schon auf dem Feld?)")
    return Step("done")


def plan(scene: Scene, state: State) -> Step:
    if not MIT_BOX:
        return plan_felder(scene, state)
    loc = scene.location
    for c in BLOCKS:
        if loc.get(c) == "table" and c in state.confirmed:
            loc[c] = f"square_{c}"  # ihr habt mit "f" bestaetigt, dass er richtig liegt
        elif loc.get(c) == "table":  # liegt (wieder) auf dem Tisch
            state.aside.discard(c)
            state.stowed.discard(c)
        elif loc.get(c) == "box":
            state.aside.discard(c)
            state.stowed.add(c)
        elif loc.get(c) is None and c in state.stowed:
            loc[c] = "box"  # in der Box, von spaeter verstauten Kloetzen verdeckt
        elif loc.get(c) is None:
            # nicht auf dem Tisch und nicht verstaut -> liegt auf seiner Farbflaeche
            # (die Flaechen blendet die Kamera wegen der Kreide aus)
            loc[c] = f"square_{c}"
    state.order = list(BLOCKS)

    on_table = [c for c in BLOCKS if loc.get(c) == "table"]
    if state.phase == "build":  # = sortieren
        if on_table:
            return Step("move", on_table[0], "square", "liegt auf dem Tisch")
        missing = [c for c in BLOCKS if loc.get(c) is None]
        if missing:
            return Step("help", reason=f"{missing[0]} ist nicht zu sehen")
        state.phase = "unbuild"  # alles sortiert -> verstauen

    # verstauen
    if on_table:
        return Step("move", on_table[0], "square", "liegt wieder auf dem Tisch")
    for c in BLOCKS:
        if loc.get(c) == f"square_{c}":
            return Step("move", c, "box", "liegt auf seiner Flaeche")
    missing = [c for c in BLOCKS if loc.get(c) is None]
    if missing:
        return Step("help", reason=f"{missing[0]} ist nicht zu sehen")
    return Step("done")


def step_succeeded(step: Step, scene: Scene) -> bool:
    where = scene.location.get(step.color or "")
    if step.target == "box":
        # Greifer-Kamera hat in die Box geschaut; ohne sie: nicht mehr auf dem Tisch
        return where == "box" if scene.cfg.get("_use_wrist") else where != "table"
    return where not in ("table", "box")  # Flaeche selbst wird nicht angeschaut (Kreide)


def vision_cfg(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    missing = [z for z in ["workspace"] + [f"square_{c}" for c in BLOCKS] if z not in cfg["zones"]]
    missing += [f"Referenzflaeche {c}" for c in BLOCKS if not cfg["ref_area"].get(c)]
    if missing:
        sys.exit(f"{args.config}: es fehlt {', '.join(missing)}. Zuerst `python vision.py calibrate`.")
    if os.environ.get("TOP_CAM"):
        cfg["camera"] = os.environ["TOP_CAM"]
    cfg["table_mode"] = True
    cfg["_plan_box_look"] = False  # zum Planen reicht Tisch + Gedaechtnis; Box nur nach dem Verstauen pruefen
    # Nicht mehr mit der Greifer-Kamera in die Box schauen (Schau-Position war unzuverlaessig):
    # nach jedem "in die Box"-Schritt bestaetigt ihr im Terminal selbst, ob der Klotz drin ist.
    cfg["_use_wrist"] = False
    cfg["_ask_box"] = True
    if MIT_BOX:
        print("Box-Kontrolle: von Hand (nach jedem Box-Schritt Enter = drin, n = nicht drin)")
    return cfg


def main() -> None:
    global ORDER
    ORDER = order_from_argv(sys.argv)
    if ORDER != list(BLOCKS):
        print(f"Reihenfolge: {' > '.join(ORDER)}  (trainiert wurde immer {' > '.join(BLOCKS)})")
    daten = tower.HERE / "old" / "datasets" if MIT_BOX else tower.HERE / "datasets"  # alte Daten liegen in old/
    os.environ.setdefault("DATASET_ROOT", str(daten / ("sort" if MIT_BOX else "felder")))
    os.environ.setdefault("DATASET_REPO_ID", "local/grp4_sort" if MIT_BOX else "local/grp4_felder")
    os.environ.setdefault("DAGGER_ROOT", str(daten / ("sort_dagger" if MIT_BOX else "felder_dagger")))
    Step.task = property(_task)  # type: ignore[method-assign,assignment]
    Step.describe = _describe  # type: ignore[method-assign]
    tower.TASKS = TASKS
    tower.task_square = task_square
    tower.plan = plan
    tower.step_succeeded = step_succeeded
    tower.vision_cfg = vision_cfg
    tower.RESULT_PREFIX = "sort" if MIT_BOX else "felder"
    tower.START_HINT = "Kloetze verstreut auf den Tisch legen (nicht auf die Flaechen)"
    tower.SUMMARY = [("completed", "komplett")]
    tower.__doc__ = __doc__
    tower.main()


if __name__ == "__main__":
    main()
