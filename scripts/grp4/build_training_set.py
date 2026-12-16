#!/usr/bin/env python
"""Trainings-Datensatz aus allen Quellen zusammenbauen (Original bleibt unveraendert).

    python build_training_set.py --out datasets/sort_mix --all          alles, was vorhanden ist
    python build_training_set.py --out datasets/sort_mix --all --preview   nur Vorschaubilder, nichts schreiben
    python build_training_set.py --out datasets/sort_mix --base datasets/sort --dagger datasets/sort_dagger \
        --eval datasets/eval/* --recolor --speed 0.8 1.2 \
        --grp3 datasets/pick_place_training --grp3-calib /pfad/grp3_follower.json

Quellen (jede optional, --all nimmt alle, die es gibt):
  1 --eval     erfolgreiche Modell-Versuche aus autonomen Laeufen mit --record. Nur Episoden, die in
               <ordner>/outcome.csv als Erfolg UND mit gegriffenem Klotz stehen (tower.py schreibt das).
  2 --dagger   Korrekturen aus dem DAgger-Modus (datasets/sort_dagger), alle Episoden.
  3 --recolor  Farbtausch fuer die Box-Aufgaben: "Put the green block into the box" wird zusaetzlich als
               orange und gelb gespeichert. Dafuer tauschen in jedem Bild der Quell-Klotz und der Ziel-Klotz
               ihre Farbe (HSV-Maske aus vision_config.json / vision_wrist.json, duenne Kreide-Linien werden
               von der Maske ignoriert). Die Farbflaechen bleiben, wie sie sind. Nur fuer Box-Aufgaben, weil
               dort das Ziel fuer jede Farbe dasselbe ist.
  4 --grp3     Daten von Gruppe 3 (gruener Klotz in Behaelter) mit eigenem Task-Text (--grp3-task).
               Gelenkwinkel werden von der grp3- auf die grp4-Kalibrierung umgerechnet (--grp3-calib);
               ohne grp3-Kalibrierung wird die Quelle uebersprungen. Kameras muessen gleich heissen und
               gleich gross sein.
  5 --speed    jede Basis-Episode zusaetzlich schneller/langsamer abgespielt (0.8 = langsamer, 1.2 = schneller).

Jede Episode wird neu kodiert (Bilder dekodieren -> ggf. veraendern -> speichern). Das dauert: grob
1 Minute pro 1000 Bilder. Am Ende steht eine Uebersicht pro Quelle und Teilaufgabe.
Danach:  ./train.sh --dataset datasets/sort_mix --name smolvla_sort_mix
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from vision import BLOCKS, color_mask, load_config

HERE = Path(__file__).resolve().parent
SKIP = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
CAM_CONFIG = {"top": HERE / "vision_config.json", "wrist": HERE / "vision_wrist.json"}
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MAX_RES = 4095


# --------------------------------------------------------------------------- Hilfen


def open_ds(path: Path) -> LeRobotDataset:
    return LeRobotDataset(f"local/{path.name}", root=path)


def ep_range(ds: LeRobotDataset, ep: int) -> tuple[int, int]:
    e = ds.meta.episodes[ep]
    return int(e["dataset_from_index"]), int(e["dataset_to_index"])


def ep_task(ds: LeRobotDataset, ep: int) -> str:
    tasks = ds.meta.episodes[ep].get("tasks")
    if tasks is not None and len(tasks):
        return str(tasks[0])
    a, _ = ep_range(ds, ep)
    return str(ds[a]["task"])


def same_features(a: LeRobotDataset, b: LeRobotDataset) -> str | None:
    """None = passt, sonst Grund."""
    fa = {k: (v["dtype"], tuple(v["shape"])) for k, v in a.features.items() if k not in SKIP}
    # Zusaetzliche Merkmale der Quelle (z. B. "intervention" aus dem DAgger-Modus) sind egal:
    # kopiert werden nur die Merkmale der Basis (siehe to_frame).
    fb = {k: (v["dtype"], tuple(v["shape"])) for k, v in b.features.items() if k in fa}
    if fa != fb:
        diff = sorted(set(fa.items()) ^ set(fb.items()))
        return f"andere Merkmale: {diff[:4]}"
    if a.fps != b.fps:
        return f"andere fps ({b.fps} statt {a.fps})"
    return None


def to_frame(item: dict, features: dict) -> dict:
    frame = {"task": item["task"]}
    for k, f in features.items():
        v = item[k]
        if f["dtype"] in ("video", "image"):
            frame[k] = (v.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)  # RGB, HxWxC
        else:
            frame[k] = v.numpy().astype(np.float32)
    return frame


# --------------------------------------------------------------------------- 3 Farbtausch


def box_color(task: str) -> str | None:
    for c in BLOCKS:
        if task == f"Put the {c} block into the box":
            return c
    return None


def cam_name(key: str) -> str | None:
    return next((n for n in CAM_CONFIG if key.endswith(n)), None)


def _mid(rng: list[int]) -> tuple[float, float, float]:
    return (rng[0] + rng[1]) / 2, (rng[2] + rng[3]) / 2, (rng[4] + rng[5]) / 2


def swap_colors(rgb: np.ndarray, a: str, b: str, cfg: dict) -> np.ndarray:
    """Klotz-Farben a <-> b tauschen (Hue verschieben, Saettigung/Helligkeit anpassen)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blur = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2HSV)
    open_px = cfg.get("open_px", 5)
    masks = {c: color_mask(blur, cfg["colors"][c], open_px) > 0 for c in (a, b)}
    out = hsv.astype(np.float32)
    for src, dst in ((a, b), (b, a)):
        m = masks[src] & ~masks[dst]
        if not m.any():
            continue
        (hs, ss, vs), (hd, sd, vd) = _mid(cfg["colors"][src]), _mid(cfg["colors"][dst])
        out[..., 0][m] = (hsv[..., 0][m] - hs + hd) % 180
        out[..., 1][m] = np.clip(hsv[..., 1][m] * (sd / max(ss, 1)), 0, 255)
        out[..., 2][m] = np.clip(hsv[..., 2][m] * (vd / max(vs, 1)), 0, 255)
    return cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_HSV2RGB)


# --------------------------------------------------------------------------- 4 Kalibrierung umrechnen


def calib_converter(src_file: Path, dst_file: Path):
    """Gelenkwerte von einer Kalibrierung in eine andere umrechnen (gleicher Arm, LeRobot-Normierung:
    Gelenke in Grad = (roh - Mitte) * 360/4095, Greifer 0..100 ueber den Bereich; Feetech: roh = echt - offset)."""
    src, dst = json.loads(src_file.read_text()), json.loads(dst_file.read_text())

    def convert(vec: np.ndarray) -> np.ndarray:
        out = vec.astype(np.float64).copy()
        for i, j in enumerate(JOINTS):
            s, d = src[j], dst[j]
            if j == "gripper":
                n = 100 - vec[i] if s.get("drive_mode") else vec[i]
                raw = s["range_min"] + n / 100 * (s["range_max"] - s["range_min"])
            else:
                raw = vec[i] * MAX_RES / 360 + (s["range_min"] + s["range_max"]) / 2
            raw = raw + s["homing_offset"] - d["homing_offset"]
            if j == "gripper":
                raw = min(max(raw, d["range_min"]), d["range_max"])
                n = (raw - d["range_min"]) / (d["range_max"] - d["range_min"]) * 100
                out[i] = 100 - n if d.get("drive_mode") else n
            else:
                out[i] = (raw - (d["range_min"] + d["range_max"]) / 2) * 360 / MAX_RES
        return out.astype(np.float32)

    return convert


# --------------------------------------------------------------------------- Plan erstellen


class Job:
    """Eine Ausgabe-Episode: Quelle, Episode, Bild-Indizes, Task, Veraenderung."""

    def __init__(self, source: str, ds: LeRobotDataset, ep: int, task: str, idx=None, swap=None, joints=None):
        self.source, self.ds, self.ep, self.task = source, ds, ep, task
        a, b = ep_range(ds, ep)
        self.idx = list(range(a, b)) if idx is None else idx
        self.swap, self.joints = swap, joints


def success_episodes(folder: Path) -> list[int]:
    f = folder / "outcome.csv"
    if not f.exists():
        return []
    rows = list(csv.DictReader(f.open()))
    return [int(r["episode"]) for r in rows if r["success"] == "1" and r.get("grasped", "1") != "0"]


def plan(args: argparse.Namespace) -> tuple[LeRobotDataset, list[Job]]:
    base = open_ds(args.base)
    jobs = [Job("basis", base, ep, ep_task(base, ep)) for ep in range(base.num_episodes)]

    def add_dataset(path: Path, source: str, eps: list[int] | None = None, **kw) -> None:
        if not (path / "meta" / "info.json").exists():
            print(f"  [{source}] {path}: kein Datensatz, uebersprungen")
            return
        ds = open_ds(path)
        why = same_features(base, ds)
        if why:
            print(f"  [{source}] {path.name}: passt nicht zur Basis ({why}), uebersprungen")
            return
        chosen = range(ds.num_episodes) if eps is None else eps
        for ep in chosen:
            jobs.append(Job(source, ds, ep, kw.get("task") or ep_task(ds, ep), joints=kw.get("joints")))

    # 1 erfolgreiche Modell-Versuche
    for folder in args.eval or []:
        eps = success_episodes(Path(folder))
        if eps:
            add_dataset(Path(folder), "modell-erfolg", eps)
        else:
            print(f"  [modell-erfolg] {Path(folder).name}: keine Erfolge in outcome.csv")
    # 2 DAgger
    if args.dagger:
        add_dataset(args.dagger, "dagger")
    # 3 Farbtausch (Basis + DAgger-Box-Episoden)
    if args.recolor:
        for job in [j for j in jobs if j.source in ("basis", "dagger")]:
            c = box_color(job.task)
            if c:
                for other in BLOCKS:
                    if other != c:
                        jobs.append(Job("farbtausch", job.ds, job.ep, f"Put the {other} block into the box",
                                        idx=job.idx, swap=(c, other)))
    # 4 grp3
    if args.grp3:
        if not args.grp3_calib or not Path(args.grp3_calib).exists():
            print("  [grp3] ohne --grp3-calib (Kalibrierung des grp3-Followers) nicht umrechenbar, uebersprungen")
        else:
            conv = calib_converter(Path(args.grp3_calib), HERE.parent.parent / "setup" / "calibration" / "grp4_follower.json")
            add_dataset(args.grp3, "grp3", task=args.grp3_task, joints=conv)
    # 5 Tempo
    for f in args.speed or []:
        for job in [j for j in jobs if j.source == "basis"]:
            n = len(job.idx)
            pick = np.round(np.arange(0, n, f)).astype(int)
            pick = pick[pick < n]
            jobs.append(Job(f"tempo x{f}", job.ds, job.ep, job.task, idx=[job.idx[i] for i in pick]))
    return base, jobs


# --------------------------------------------------------------------------- Ausfuehren


def render(job: Job, i: int, features: dict, cam_cfgs: dict) -> dict:
    frame = to_frame(job.ds[i], features)
    frame["task"] = job.task
    if job.swap:
        for k, f in features.items():
            name = cam_name(k)
            if f["dtype"] in ("video", "image") and name in cam_cfgs:
                frame[k] = swap_colors(frame[k], *job.swap, cam_cfgs[name])
    if job.joints is not None:
        frame["action"] = job.joints(frame["action"])
        frame["observation.state"] = job.joints(frame["observation.state"])
    return frame


def preview(jobs: list[Job], features: dict, cam_cfgs: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for job in [j for j in jobs if j.swap][:6]:
        mid = job.idx[len(job.idx) // 3]
        orig, new = to_frame(job.ds[mid], features), render(job, mid, features, cam_cfgs)
        rows = [np.hstack([orig[k], new[k]]) for k, f in features.items() if f["dtype"] in ("video", "image")]
        name = out / f"farbtausch_ep{job.ep}_{job.swap[0]}_zu_{job.swap[1]}.jpg"
        cv2.imwrite(str(name), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
        print(f"  Vorschau: {name}  (links original, rechts getauscht)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, default=HERE / "datasets" / "felder")
    p.add_argument("--all", action="store_true", help="alle vorhandenen Quellen mit Standardwerten")
    p.add_argument("--eval", nargs="*", help="Ordner aus run_sort.sh --record (datasets/eval/...)")
    p.add_argument("--dagger", type=Path)
    p.add_argument("--recolor", action="store_true")
    p.add_argument("--grp3", type=Path)
    p.add_argument("--grp3-calib", help="Kalibrierung des grp3-Followers (JSON)")
    p.add_argument("--grp3-task", default="Put the green block into the blue container")
    p.add_argument("--speed", nargs="*", type=float)
    p.add_argument("--preview", action="store_true", help="nur Plan + Vorschaubilder, nichts schreiben")
    args = p.parse_args()
    args.base, args.out = args.base.resolve(), args.out.resolve()

    if args.all:
        d = HERE / "datasets"
        args.eval = args.eval or sorted(str(x.parent) for x in d.glob("eval/*/outcome.csv"))
        args.dagger = args.dagger or (d / "felder_dagger" if (d / "felder_dagger").exists() else None)
        args.recolor = True
        if args.grp3 is None:
            found = sorted(glob.glob(str(d / "pick_place_*")))
            args.grp3 = Path(found[0]) if found else None
        args.speed = args.speed or [0.8, 1.2]
    if args.out == args.base:
        raise SystemExit("--out darf nicht der Basis-Datensatz sein.")

    print(f"Basis: {args.base}")
    base, jobs = plan(args)
    features = {k: v for k, v in base.features.items() if k not in SKIP}
    cam_cfgs = {n: load_config(f) for n, f in CAM_CONFIG.items() if f.exists()}

    print("\nGeplante Episoden:")
    for (src, task), n in sorted(Counter((j.source, j.task) for j in jobs).items()):
        print(f"  {n:>4}  {src:<14} {task}")
    frames = sum(len(j.idx) for j in jobs)
    print(f"  Summe: {len(jobs)} Episoden, {frames} Bilder (~{frames / 1000:.0f} min)")

    if args.preview:
        preview(jobs, features, cam_cfgs, HERE / "results" / "build_preview")
        return

    tmp = args.out.with_name(args.out.name + "_neu")
    shutil.rmtree(tmp, ignore_errors=True)
    out = LeRobotDataset.create(repo_id=f"local/{args.out.name}", root=tmp, fps=base.fps, features=features,
                                robot_type=base.meta.robot_type, use_videos=True)
    for n, job in enumerate(jobs, 1):
        for i in job.idx:
            out.add_frame(render(job, i, features, cam_cfgs))
        out.save_episode()
        print(f"  {n}/{len(jobs)} {job.source}: {job.task} ({len(job.idx)} Bilder)")
    out.finalize()
    if args.out.exists():
        old = args.out.with_name(args.out.name + "_alt")
        shutil.rmtree(old, ignore_errors=True)
        args.out.rename(old)
        print(f"Vorherige Version gesichert: {old}")
    tmp.rename(args.out)
    (args.out / "quellen.json").write_text(json.dumps(
        [{"source": j.source, "task": j.task, "from": str(j.ds.root), "episode": j.ep, "frames": len(j.idx)} for j in jobs],
        indent=1))
    print(f"\nFertig: {args.out}  (Herkunft jeder Episode: quellen.json)")
    print(f"Trainieren:  ./train.sh --dataset {args.out.relative_to(HERE)} --name smolvla_{args.out.name}")


if __name__ == "__main__":
    main()
