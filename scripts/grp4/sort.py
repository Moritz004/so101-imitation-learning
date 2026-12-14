#!/usr/bin/env python
"""Sortier-Aufgabe: Kloetze liegen verstreut auf dem Tisch -> jeder auf seine Farbflaeche ->
danach alle in die blaue Box zum Verstauen.

  SORTIEREN   jeder Klotz, der noch auf dem Tisch liegt, kommt auf die Flaeche seiner Farbe
  VERSTAUEN   danach jeder Klotz von seiner Flaeche in die Box

Teilaufgaben (Task-Texte):
  Put the <farbe> block on the <farbe> square
  Put the <farbe> block into the box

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
from tower import BLOCKS, Scene, State, Step, task_square
from vision import load_config


def task_box(color: str) -> str:
    return f"Put the {color} block into the box"


TASKS = [task_square(c) for c in BLOCKS] + [task_box(c) for c in BLOCKS]


def _task(self: Step) -> str | None:
    if self.kind != "move" or self.color is None:
        return None
    return task_box(self.color) if self.target == "box" else task_square(self.color)


def _describe(self: Step) -> str:
    if self.kind == "move":
        return f"{self.task}   ({self.reason})" if self.reason else str(self.task)
    return {"done": "Fertig, alle Kloetze in der Box"}.get(self.kind, f"Hilfe noetig: {self.reason}")


def plan(scene: Scene, state: State) -> Step:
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
    print("Box-Kontrolle: von Hand (nach jedem Box-Schritt Enter = drin, n = nicht drin)")
    return cfg


def main() -> None:
    os.environ.setdefault("DATASET_ROOT", str(tower.HERE / "datasets" / "sort"))
    os.environ.setdefault("DATASET_REPO_ID", "local/grp4_sort")
    Step.task = property(_task)  # type: ignore[method-assign,assignment]
    Step.describe = _describe  # type: ignore[method-assign]
    tower.TASKS = TASKS
    tower.plan = plan
    tower.step_succeeded = step_succeeded
    tower.vision_cfg = vision_cfg
    tower.RESULT_PREFIX = "sort"
    tower.START_HINT = "Kloetze verstreut auf den Tisch legen (nicht auf die Flaechen)"
    tower.SUMMARY = [("completed", "komplett")]
    tower.__doc__ = __doc__
    tower.main()


if __name__ == "__main__":
    main()
