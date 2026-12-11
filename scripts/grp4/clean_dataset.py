#!/usr/bin/env python
"""Datensatz pruefen und bereinigen (Ausreisser finden, Zittern/Spruenge aus den Aktionen glaetten).

    python clean_dataset.py check datasets/sort              Bericht pro Episode, Ausreisser markiert
    python clean_dataset.py fix datasets/sort                 Aktionen glaetten (alle Episoden behalten)
    python clean_dataset.py fix datasets/sort --drop 3 7      zusaetzlich Episode 3 und 7 weglassen
    python clean_dataset.py fix datasets/sort --drop auto     alle von `check` markierten weglassen
    python clean_dataset.py fix datasets/sort --drop auto --no-smooth   nur weglassen

`check` vergleicht jede Episode mit den anderen Episoden DERSELBEN Teilaufgabe:
  start      Abstand der Startstellung zur Ruheposition (Grad)   -> Arm startete nicht in Ruhe
  ende       Abweichung der Endstellung vom Median der Teilaufgabe -> z. B. Farbflaeche/Box stand woanders
  dauer      robuster z-Wert der Laenge                           -> Zoegern, Nachgreifen, abgebrochen
  zittern    mittlere Beschleunigung der Leader-Befehle            -> unruhige Hand
  spruenge   einzelne Bilder mit Messfehler/Sprung im Befehl
  kamera     Verschiebung der Uebersichtskamera in Pixeln gegenueber dem Median aller Episoden
             -> Kamera wurde zwischen zwei Aufnahmetagen bewegt
  hell       Helligkeit des ersten Bildes                          -> anderes Licht (Tag/Abend)

`fix` baut den Datensatz neu auf (Original bleibt als <datensatz>_vor_clean erhalten):
  * Spruenge: Median-Filter (5 Bilder) auf den Aktionen
  * Zittern:  Gauss-Glaettung ohne Verzoegerung (sigma 1.5 Bilder = 50 ms) auf den Gelenken,
              der Greifer nur Median-Filter, damit das Zugreifen schnell bleibt
  Geglaettet werden nur die AKTIONEN (Leader-Befehle = Lernziel). Kamerabilder und observation.state
  bleiben unveraendert: sie sind das, was der Roboter wirklich gesehen/gemessen hat.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HERE = Path(__file__).resolve().parent
SKIP = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
ARM = slice(0, 5)  # shoulder_pan .. wrist_roll; Index 5 = gripper

# Grenzen fuer die Markierung "Ausreisser"
START_TOL = 15.0   # Grad Abstand zur Ruheposition
END_TOL = 20.0     # Grad Abweichung der Endstellung vom Median der Teilaufgabe
Z_TOL = 3.5        # robuster z-Wert (Median/MAD) fuer Dauer und Zittern
SPIKE_DEG = 10.0   # Sprung gegenueber dem lokalen Median, der als Messfehler zaehlt
SPIKE_TOL = 3      # so viele Spruenge pro Episode sind noch ok
CAM_TOL = 10.0     # Pixel Verschiebung der Uebersichtskamera
LIGHT_TOL = 25.0   # Grauwert-Unterschied zum Median


def load(path: str) -> tuple[LeRobotDataset, Path]:
    root = Path(path).resolve()
    return LeRobotDataset(f"local/{root.name}", root=root), root


def episode_range(ds: LeRobotDataset, ep: int) -> tuple[int, int]:
    e = ds.meta.episodes[ep]
    return int(e["dataset_from_index"]), int(e["dataset_to_index"])


def episode_task(ds: LeRobotDataset, ep: int) -> str:
    tasks = ds.meta.episodes[ep].get("tasks")
    return str(tasks[0]) if tasks is not None and len(tasks) else "?"


def columns(ds: LeRobotDataset) -> tuple[np.ndarray, np.ndarray]:
    """Alle Aktionen und Zustaende ohne Video-Dekodierung."""
    hf = ds.hf_dataset.with_format("numpy")
    return np.stack(hf["action"]).astype(np.float64), np.stack(hf["observation.state"]).astype(np.float64)


def top_camera_key(ds: LeRobotDataset) -> str | None:
    keys = [k for k, f in ds.features.items() if f["dtype"] in ("video", "image")]
    return next((k for k in keys if "top" in k), keys[0] if keys else None)


def gray(img) -> np.ndarray:  # Tensor CxHxW (0..1) -> Graubild float32
    arr = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)


def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad < 1e-9:
        return np.zeros_like(x)
    return 0.6745 * (x - med) / mad


def median_filter(x: np.ndarray, k: int = 5) -> np.ndarray:
    pad = k // 2
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k, axis=0)
    return np.median(windows, axis=-1)


def gauss_filter(x: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    r = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(x, ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(x.shape[1])], axis=1)


def smooth_actions(a: np.ndarray) -> np.ndarray:
    out = median_filter(a)
    out[:, ARM] = gauss_filter(out[:, ARM])
    return out


def analyse(ds: LeRobotDataset) -> list[dict]:
    actions, states = columns(ds)
    rest_file = HERE / "rest_pose.json"
    rest = np.array(list(json.loads(rest_file.read_text())["joints"].values()))[:5] if rest_file.exists() else None
    cam = top_camera_key(ds)

    rows, firsts = [], []
    for ep in range(ds.num_episodes):
        a0, b0 = episode_range(ds, ep)
        act, st = actions[a0:b0], states[a0:b0]
        spikes = int((np.abs(act - median_filter(act)) > SPIKE_DEG).any(axis=1).sum())
        jitter = float(np.abs(np.diff(act[:, ARM], n=2, axis=0)).mean()) if len(act) > 2 else 0.0
        rows.append({
            "ep": ep, "task": episode_task(ds, ep), "frames": b0 - a0,
            "start": float(np.abs(st[0, ARM] - rest).max()) if rest is not None else 0.0,
            "end_pose": st[-1, ARM], "jitter": jitter, "spikes": spikes,
        })
        if cam:
            firsts.append(gray(ds[a0][cam]))

    for task in {r["task"] for r in rows}:
        group = [r for r in rows if r["task"] == task]
        med_end = np.median(np.stack([r["end_pose"] for r in group]), axis=0)
        z_len = robust_z(np.array([r["frames"] for r in group], dtype=float))
        z_jit = robust_z(np.array([r["jitter"] for r in group]))
        for r, zl, zj in zip(group, z_len, z_jit):
            r["end"] = float(np.abs(r["end_pose"] - med_end).max())
            r["z_len"], r["z_jit"] = float(zl), float(zj)

    if firsts:
        ref = np.median(np.stack(firsts), axis=0).astype(np.float32)
        win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
        med_light = float(np.median([f.mean() for f in firsts]))
        for r, f in zip(rows, firsts):
            r["light"] = float(f.mean() - med_light)
            # phaseCorrelate wendet das Fenster direkt auf die Eingabebilder an -> Kopien uebergeben
            (dx, dy), _ = cv2.phaseCorrelate(ref.copy(), f.copy(), win)
            r["cam"] = float(np.hypot(dx, dy))
    else:
        for r in rows:
            r["cam"] = r["light"] = 0.0

    for r in rows:
        reasons = []
        if r["start"] > START_TOL: reasons.append("start")
        if r["end"] > END_TOL: reasons.append("ende")
        if abs(r["z_len"]) > Z_TOL: reasons.append("dauer")
        if r["z_jit"] > Z_TOL: reasons.append("zittern")
        if r["spikes"] > SPIKE_TOL: reasons.append("spruenge")
        if r["cam"] > CAM_TOL: reasons.append("kamera")
        if abs(r["light"]) > LIGHT_TOL: reasons.append("hell")
        r["reasons"] = reasons
    return rows


def cmd_check(args: argparse.Namespace) -> None:
    ds, root = load(args.dataset)
    rows = analyse(ds)
    print(f"{root.name}: {ds.num_episodes} Episoden, {ds.fps} fps\n")
    print(f"{'Ep':>3} {'Bilder':>6} {'start°':>6} {'ende°':>6} {'z_dauer':>7} {'z_zitt':>6} {'sprg':>4} "
          f"{'kam px':>6} {'hell':>5}  Teilaufgabe / Auffaellig")
    for r in rows:
        mark = ("  <-- " + ", ".join(r["reasons"])) if r["reasons"] else ""
        print(f"{r['ep']:>3} {r['frames']:>6} {r['start']:>6.1f} {r['end']:>6.1f} {r['z_len']:>7.1f} "
              f"{r['z_jit']:>6.1f} {r['spikes']:>4} {r['cam']:>6.1f} {r['light']:>5.0f}  {r['task']}{mark}")

    bad = [r for r in rows if r["reasons"]]
    print(f"\nAuffaellig: {len(bad)} von {len(rows)} Episoden")
    if any("kamera" in r["reasons"] for r in bad):
        print("  kamera: Die Uebersichtskamera stand bei diesen Episoden anders. Wenn das ganze Aufnahmetage sind,\n"
              "          lieber behalten: ./train.sh trainiert mit Bild-Augmentation (das Modell lernt dann beide\n"
              "          Ansichten) - und die Kamera fuer die Tests genau so hinstellen wie bei den meisten Demos.")
    if any("ende" in r["reasons"] for r in bad):
        print("  ende:   Endstellung weicht stark ab. Stand die Farbflaeche/Box an einem anderen Ort? Dann ist die\n"
              "          Episode kein Fehler, sondern Vielfalt - nur weglassen, wenn die Ablage danebenging.")
    tasks: dict[str, int] = {}
    for r in rows:
        tasks[r["task"]] = tasks.get(r["task"], 0) + 1
    print("\nEpisoden pro Teilaufgabe:")
    for t, n in sorted(tasks.items()):
        print(f"  {n:>3}  {t}")
    if bad:
        print(f"\nWeglassen + glaetten:  python clean_dataset.py fix {args.dataset} --drop "
              + " ".join(str(r["ep"]) for r in bad))
        print("Vorher die Videos der markierten Episoden anschauen - nicht alles Markierte ist schlecht.")


def cmd_fix(args: argparse.Namespace) -> None:
    ds, src = load(args.dataset)
    if args.drop == ["auto"]:
        drop = {r["ep"] for r in analyse(ds) if r["reasons"]}
    else:
        drop = {int(x) for x in args.drop or []}
    keep = [ep for ep in range(ds.num_episodes) if ep not in drop]
    if not keep:
        raise SystemExit("Es bliebe keine Episode uebrig.")
    print(f"Behalte {len(keep)} von {ds.num_episodes} Episoden"
          + (f", lasse weg: {sorted(drop)}" if drop else "")
          + ("; Aktionen werden geglaettet" if args.smooth else ""))

    tmp = src.with_name(src.name + "_neu")
    shutil.rmtree(tmp, ignore_errors=True)
    features = {k: v for k, v in ds.features.items() if k not in SKIP}
    out = LeRobotDataset.create(repo_id=f"local/{src.name}", root=tmp, fps=ds.fps, features=features,
                                robot_type=ds.meta.robot_type, use_videos=True)
    actions, _ = columns(ds)
    for ep in keep:
        a0, b0 = episode_range(ds, ep)
        act = smooth_actions(actions[a0:b0]) if args.smooth else actions[a0:b0]
        for i in range(a0, b0):
            item = ds[i]
            frame = {"task": item["task"]}
            for k in features:
                v = item[k]
                if features[k]["dtype"] in ("video", "image"):
                    frame[k] = (v.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                else:
                    frame[k] = v.numpy()
            frame["action"] = act[i - a0].astype(np.float32)
            out.add_frame(frame)
        out.save_episode()
        print(f"  Episode {ep} fertig ({b0 - a0} Bilder)")
    out.finalize()

    backup = src.with_name(src.name + "_vor_clean")
    shutil.rmtree(backup, ignore_errors=True)
    src.rename(backup)
    tmp.rename(src)
    print(f"Fertig. Neuer Datensatz: {src}\nOriginal gesichert: {backup}")
    print("Hinweis: Episoden sind neu durchnummeriert.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="Bericht pro Episode")
    c.add_argument("dataset")
    f = sub.add_parser("fix", help="Datensatz neu aufbauen: weglassen + glaetten")
    f.add_argument("dataset")
    f.add_argument("--drop", nargs="*", help="Episoden-Nummern oder 'auto'")
    f.add_argument("--no-smooth", dest="smooth", action="store_false", help="Aktionen nicht glaetten")
    args = p.parse_args()
    {"check": cmd_check, "fix": cmd_fix}[args.cmd](args)


if __name__ == "__main__":
    main()
