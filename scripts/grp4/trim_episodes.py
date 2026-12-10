#!/usr/bin/env python
"""Anfang einzelner Episoden abschneiden (z. B. wenn der Follower nicht in Ruhe startete).

Baut den Datensatz neu auf (alle Episoden, die genannten gekuerzt). Das Original bleibt als
<datensatz>_vor_schnitt erhalten.

    python trim_episodes.py datasets/sort 0:20          Episode 0: die ersten 20 Bilder weg
    python trim_episodes.py datasets/sort 0:20 7:15     mehrere Episoden
    python trim_episodes.py datasets/sort auto          automatisch: alles vor Erreichen der Ruheposition
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HERE = Path(__file__).resolve().parent
REST_TOL = 15  # Grad: so nah an der Ruheposition gilt als "in Ruhe"
SKIP = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def auto_cut(ds: LeRobotDataset, ep: int, rest: np.ndarray) -> int:
    """Erstes Bild, ab dem der Arm in Ruhe ist UND still steht (0, wenn er schon in Ruhe startet)."""
    a, b = ds.meta.episodes[ep]["dataset_from_index"], ds.meta.episodes[ep]["dataset_to_index"]
    first = ds[a]["observation.state"].numpy()[:5]
    if np.abs(first - rest[:5]).max() <= REST_TOL:
        return 0
    prev = first
    for i in range(1, min(b - a, 150)):
        s = ds[a + i]["observation.state"].numpy()[:5]
        if np.abs(s - rest[:5]).max() <= REST_TOL and np.abs(s - prev).max() < 1.0:
            return i
        prev = s
    return 0


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src = Path(sys.argv[1]).resolve()
    ds = LeRobotDataset(f"local/{src.name}", root=src)
    rest = np.array(list(json.loads((HERE / "rest_pose.json").read_text())["joints"].values()))
    if sys.argv[2] == "auto":
        cuts = {ep: auto_cut(ds, ep, rest) for ep in range(ds.num_episodes)}
        cuts = {ep: n for ep, n in cuts.items() if n}
    else:
        cuts = {int(e): int(n) for e, n in (x.split(":") for x in sys.argv[2:])}
    if not cuts:
        print("Nichts zu schneiden - alle Episoden starten in Ruhe.")
        return
    print("Schneide:", ", ".join(f"Episode {e}: erste {n} Bilder ({n / ds.fps:.1f} s)" for e, n in cuts.items()))

    tmp = src.with_name(src.name + "_neu")
    shutil.rmtree(tmp, ignore_errors=True)
    features = {k: v for k, v in ds.features.items() if k not in SKIP}
    out = LeRobotDataset.create(repo_id=f"local/{src.name}", root=tmp, fps=ds.fps, features=features,
                                robot_type=ds.meta.robot_type, use_videos=True)
    for ep in range(ds.num_episodes):
        a, b = ds.meta.episodes[ep]["dataset_from_index"], ds.meta.episodes[ep]["dataset_to_index"]
        for i in range(a + cuts.get(ep, 0), b):
            item = ds[i]
            frame = {"task": item["task"]}
            for k in features:
                v = item[k]
                if features[k]["dtype"] in ("video", "image"):
                    frame[k] = (v.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                else:
                    frame[k] = v.numpy()
            out.add_frame(frame)
        out.save_episode()
        print(f"  Episode {ep} fertig ({b - a - cuts.get(ep, 0)} Bilder)")
    out.finalize()

    backup = src.with_name(src.name + "_vor_schnitt")
    shutil.rmtree(backup, ignore_errors=True)
    src.rename(backup)
    tmp.rename(src)
    print(f"Fertig. Neuer Datensatz: {src}\nOriginal gesichert: {backup}")


if __name__ == "__main__":
    main()
