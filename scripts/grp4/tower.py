#!/usr/bin/env python
"""Turm-Aufgabe: Planer, Aufnahme und autonomer Ablauf.

Ablauf der Aufgabe
  AUFBAU   gruen (Basis) -> orange/gelb -> gelb/orange
           * Reihenfolge orange/gelb: Ist beim Start GELB sichtbar und ORANGE nicht, kommt gelb zuerst,
             sonst orange.
           * Liegt der naechste benoetigte Klotz verdeckt im Kasten, werden die Kloetze darueber
             zuerst herausgenommen und auf ihre Farbflaeche gelegt ("weggelegt").
           * Liegt ein falscher Klotz oben auf dem Turm, wird er auf seine Flaeche gelegt.
  ANSCHAUEN  Turm 5 s stehen lassen, per Kamera die Reihenfolge pruefen
  ABBAU    jeweils obersten Klotz vom Turm auf seine Farbflaeche, bis alle auf ihren Flaechen liegen

Jeder Schritt ist eine kurze Teilaufgabe mit eigenem Task-Text (siehe TASKS). Das Modell
(SmolVLA, sprachgesteuert) fuehrt eine Teilaufgabe aus, der Planer entscheidet per HSV, welche als
Naechstes kommt, und prueft nach jedem Schritt, ob er geklappt hat.

Unterbefehle (normalerweise ueber die Shell-Wrapper aufrufen, die config.sh laden):
    plan     Szene einmal ansehen, naechsten Schritt anzeigen (zum Testen der Erkennung)
    record   Demonstrationen aufnehmen; der Planer schlaegt die passende Teilaufgabe vor
    run      Autonomer Ablauf mit trainiertem Modell + Auswertung (--manual: ihr spielt das Modell)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import select
import signal
import subprocess
import sys
import termios
import time
import tty
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2

import grip_check
import look as box_look
from vision import BLOCKS, DEFAULT_CONFIG, Scene, draw, grab_frame, load_config, observe

HERE = Path(__file__).resolve().parent
HOLD_SECONDS = 5
# von sort.py ueberschrieben (gleiche Maschinerie, andere Aufgabe)
RESULT_PREFIX = "tower"
START_HINT = "Kloetze in den Kasten legen"
SUMMARY = [("tower_built", "Turm gebaut"), ("tower_ok", "Turm korrekt"), ("completed", "komplett")]


# --------------------------------------------------------------------------- Teilaufgaben


def task_tower(color: str) -> str:
    if color == BLOCKS[0]:
        return f"Place the {color} block as the base of the tower"
    return f"Put the {color} block on top of the tower"


def task_square(color: str) -> str:
    return f"Put the {color} block on the {color} square"


TASKS = [task_tower(c) for c in BLOCKS] + [task_square(c) for c in BLOCKS]


# --------------------------------------------------------------------------- Planer


@dataclass
class State:
    order: list[str] = field(default_factory=list)  # Ziel-Reihenfolge des Turms, unten -> oben
    phase: str = "build"  # build | unbuild
    tower_ok: bool | None = None  # Ergebnis der Pruefung beim Anschauen
    aside: set[str] = field(default_factory=set)  # auf ihre Farbflaeche gelegt (Gedaechtnis, keine Kamera)
    stowed: set[str] = field(default_factory=set)  # in die Box verstaut (Sortier-Aufgabe)
    confirmed: set[str] = field(default_factory=set)  # von Hand als "liegt richtig" bestaetigt (--until-key, f)


@dataclass
class Step:
    kind: str  # move | hold | done | help
    color: str | None = None
    target: str | None = None  # tower | square
    reason: str = ""

    @property
    def task(self) -> str | None:
        if self.kind != "move" or self.color is None:
            return None
        return task_tower(self.color) if self.target == "tower" else task_square(self.color)

    def describe(self) -> str:
        if self.kind == "move":
            return f"{self.task}   ({self.reason})" if self.reason else str(self.task)
        return {"hold": "Turm fertig -> 5 s anschauen", "done": "Fertig, alle Kloetze auf ihren Flaechen"}.get(
            self.kind, f"Hilfe noetig: {self.reason}"
        )


def decide_order(scene: Scene) -> list[str]:
    # "gesehen" = irgendwo sichtbar, auch teilweise verdeckt in der Box.
    # Sind beide sichtbar, kommt der zuerst, der weiter oben liegt (freier).
    def visible(c: str) -> bool:
        return scene.location.get(c) is not None

    if visible("yellow") and visible("orange"):
        yellow_first = scene.free.get("yellow", True) and not scene.free.get("orange", True)
    else:
        yellow_first = visible("yellow")
    return ["green"] + (["yellow", "orange"] if yellow_first else ["orange", "yellow"])


def remember(scene: Scene, state: State) -> None:
    """Die Uebersichtskamera prueft nur den Turm. Ein Klotz, der weder im Turm noch in der Box zu
    sehen ist und den wir auf seine Farbflaeche gelegt haben, gilt als dort liegend."""
    for c in BLOCKS:
        where = scene.location.get(c)
        if where in ("tower", "box"):
            state.aside.discard(c)
        elif where is None and c in state.aside:
            scene.location[c] = f"square_{c}"


def plan(scene: Scene, state: State) -> Step:
    remember(scene, state)
    if not state.order:
        state.order = decide_order(scene)
    tower, loc = scene.tower, scene.location

    if state.phase == "build":
        # falscher Klotz im Turm -> oberster runter
        if tower and tower != state.order[: len(tower)]:
            return Step("move", tower[-1], "square", "falscher Klotz oben auf dem Turm")
        if len(tower) == len(state.order):
            return Step("hold")
        need = state.order[len(tower)]
        where = loc.get(need)
        if where is not None and where != "box":
            return Step("move", need, "tower", f"liegt auf {where}")
        if where == "box" and scene.free.get(need):
            return Step("move", need, "tower", "liegt frei im Kasten")
        # benoetigter Klotz verdeckt -> oben liegende Kloetze aus dem Kasten weglegen
        blockers = [c for c in BLOCKS if c != need and c not in tower and loc.get(c) == "box"]
        centers = getattr(scene, "box_centers", {})

        def blocker_rank(c: str) -> tuple[float, float]:
            # zuerst den Klotz, der am naechsten am verdeckten liegt (von oben gesehen), dann den freiesten
            if need in centers and c in centers:
                (x1, y1), (x2, y2) = centers[need], centers[c]
                dist = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
            else:
                dist = float("inf")
            return (0 if scene.free.get(c) else 1, dist if dist != float("inf") else -scene.free_score.get(c, 0))

        blockers.sort(key=blocker_rank)
        if blockers:
            return Step("move", blockers[0], "square", f"{need} ist verdeckt, {blockers[0]} liegt darueber")
        if where == "box":
            return Step("move", need, "tower", "teilweise verdeckt, aber nichts anderes darueber")
        return Step("help", reason=f"{need} ist nicht zu sehen")

    # Abbau
    if tower:
        return Step("move", tower[-1], "square", "oberster Klotz im Turm")
    for c in BLOCKS:
        if loc.get(c) != f"square_{c}":
            if loc.get(c) is None:
                return Step("help", reason=f"{c} ist nicht zu sehen")
            return Step("move", c, "square", f"liegt noch auf {loc.get(c)}")
    return Step("done")


def step_succeeded(step: Step, scene: Scene) -> bool:
    if step.target == "tower":
        return bool(scene.tower) and scene.tower[-1] == step.color
    # Farbflaeche: wird nicht angeschaut -> geschafft, wenn der Klotz weder im Turm noch in der Box ist
    return scene.location.get(step.color) not in ("tower", "box")


# --------------------------------------------------------------------------- Hilfen


class Env:
    """Hardware-Einstellungen, von den Shell-Wrappern aus config.sh exportiert."""

    def __init__(self) -> None:
        g = os.environ.get
        self.follower_port = g("FOLLOWER_PORT", "/dev/so101_follower")
        self.follower_id = g("FOLLOWER_ID", "grp4_follower")
        self.leader_port = g("LEADER_PORT", "/dev/so101_leader")
        self.leader_id = g("LEADER_ID", "grp4_leader")
        self.cameras = g("CAMERAS", "")
        self.top_cam = g("TOP_CAM", "")
        self.fps = g("FPS", "30")
        if not self.cameras:
            sys.exit("CAMERAS nicht gesetzt - bitte ueber record_tower.sh / run_tower.sh starten.")

    def robot_args(self) -> list[str]:
        return [
            "--robot.type=so101_follower",
            f"--robot.port={self.follower_port}",
            f"--robot.id={self.follower_id}",
            f"--robot.cameras={self.cameras}",
        ]


def merge_box_view(scene: Scene, top: Scene) -> None:
    """Was in der Box liegt, kommt aus der Ansicht von oben (Greifer-Kamera)."""
    scene.box_centers = {c: top.blobs[c][0].center for c in BLOCKS if top.blobs.get(c)}  # type: ignore[attr-defined]
    for c in BLOCKS:
        if scene.location.get(c) in ("tower",) or str(scene.location.get(c)).startswith("square_"):
            continue  # Turm / Farbflaeche sieht die Uebersichtskamera
        if top.location.get(c) == "box":
            scene.location[c] = "box"
            scene.free[c] = top.free.get(c, False)
            scene.free_score[c] = top.free_score.get(c, 0.0)
        elif scene.location.get(c) == "box":
            scene.location[c] = None  # von oben nicht zu sehen -> komplett verdeckt


def look(cfg: dict, save: Path | None = None, text: str | None = None, box: bool | str = True) -> Scene:
    """Uebersichtskamera; falls eingerichtet und noetig zusaetzlich von oben in die Box schauen."""
    frame = grab_frame(cfg)
    scene = observe(frame, cfg)
    scene.frame = frame  # type: ignore[attr-defined]
    # box=True: fuer die Planung (abschaltbar ueber _plan_box_look), box="check": Erfolgskontrolle
    wanted = box == "check" or (box is True and cfg.get("_plan_box_look", True))
    if wanted and cfg.get("_use_wrist") and any(scene.location.get(c) in ("box", None, "elsewhere") for c in BLOCKS):
        if cfg.get("_confirm_moves"):
            ask("Arm faehrt jetzt ueber die Box und schaut hinein. Weg frei? Enter ")
        print("(Arm faehrt kurz ueber die Box und schaut hinein ...)")
        box_img = save.with_name(save.stem + "_box.jpg") if save is not None else None
        merge_box_view(scene, box_look.look_box(box_img))
    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save), draw(frame, scene, text))
    return scene


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return "q"


def vision_cfg(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    zones = ["workspace", "tower"] + ([] if cfg.get("tower_only", True) else [f"square_{c}" for c in BLOCKS])
    missing = [z for z in zones if z not in cfg["zones"]]
    missing += [f"Referenzflaeche {c}" for c in BLOCKS if not cfg["ref_area"].get(c)]
    if missing:
        sys.exit(f"{args.config}: es fehlt {', '.join(missing)}. Zuerst `python vision.py calibrate`.")
    cam = os.environ.get("TOP_CAM")
    if cam:
        cfg["camera"] = cam
    cfg["_use_wrist"] = box_look.enabled() and not getattr(args, "no_wrist", False)
    if box_look.POSE_FILE.exists() and not box_look.WRIST_CONFIG.exists():
        print("HINWEIS: Schau-Position vorhanden, aber Greifer-Kamera nicht kalibriert -> "
              "`python look.py calibrate`. Bis dahin nur Uebersichtskamera.")
    print("Box-Ansicht von oben:", "AN" if cfg["_use_wrist"] else "aus (nur Uebersichtskamera)")
    if not cfg["_use_wrist"] and cfg.get("tower_only", True):
        print("ACHTUNG: Die Uebersichtskamera schaut nur auf den Turm-Platz - ohne Box-Ansicht von oben "
              "sieht niemand die Kloetze in der Box.")
    return cfg


# --------------------------------------------------------------------------- plan


def cmd_plan(args: argparse.Namespace) -> None:
    cfg = vision_cfg(args)
    out = HERE / "results" / "plan.jpg"
    scene = look(cfg, out)
    state = State(phase=args.phase)
    step = plan(scene, state)
    cv2.imwrite(str(out), draw(scene.frame, scene, step.describe()))  # type: ignore[attr-defined]
    print(json.dumps(scene.summary(), indent=2))
    print(f"Turm-Reihenfolge: {' > '.join(state.order)}")
    print(f"Naechster Schritt: {step.describe()}")
    print(f"Bild: {out}")


# --------------------------------------------------------------------------- record


def task_counts(log: Path) -> dict[str, int]:
    counts = dict.fromkeys(TASKS, 0)
    if log.exists():
        with log.open() as f:
            for row in csv.DictReader(f):
                counts[row["task"]] = counts.get(row["task"], 0) + int(row["after"]) - int(row["before"])
    return counts


def dataset_episodes(root: Path) -> int:
    info = root / "meta" / "info.json"
    return json.loads(info.read_text())["total_episodes"] if info.exists() else 0


def cmd_record(args: argparse.Namespace) -> None:
    env, cfg = Env(), vision_cfg(args)
    cfg["_confirm_moves"] = True  # beim Aufnehmen bewegt sich der Arm nie ohne Bestaetigung
    root = Path(os.environ.get("DATASET_ROOT", HERE / "datasets" / "tower"))
    repo_id = os.environ.get("DATASET_REPO_ID", "local/grp4_tower")
    log = root.parent / f"{root.name}_tasks.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    if not log.exists():
        log.write_text("time,task,before,after\n")

    mon_dir = HERE / "results" / "monitor"
    mon_log = mon_dir / f"record_{datetime.now():%Y%m%d_%H%M%S}.csv"
    print(f"Motor-Ueberwachung waehrend der Aufnahme -> {mon_log}")
    try:
        state = State()
        while True:
            counts = task_counts(log)
            print(f"\n=== Datensatz {root.name}: {dataset_episodes(root)} Episoden ===")
            for i, t in enumerate(TASKS, 1):
                print(f"  [{i}] {counts[t]:3d}  {t}")

            scene = look(cfg)
            step = plan(scene, state)
            print(f"\nTurm: {' > '.join(scene.tower) or '-'}   Ziel: {' > '.join(state.order)}   Phase: {state.phase}")
            print(f"Vorschlag: {step.describe()}")

            if step.kind == "hold":
                ask("Turm fertig. Enter -> Abbau-Phase ")
                state.phase = "unbuild"
                continue
            if step.kind == "done":
                ask(f"Sequenz fertig! {START_HINT} (andere Anordnung!), dann Enter ")
                state = State()
                continue

            ans = ask(
                f"Enter = Vorschlag aufnehmen | 1-{len(TASKS)} = andere Teilaufgabe | n = neue Sequenz | "
                + ("a = Abbau-Phase | " if len(TASKS) > len(BLOCKS) else "") + "q = Ende\n> "
            )
            if ans == "q":
                break
            if ans == "n":
                state = State()
                continue
            if ans == "a":
                state.phase = "unbuild"
                continue
            if ans.isdigit() and 1 <= int(ans) <= len(TASKS):
                task = TASKS[int(ans) - 1]
            elif ans == "" and step.task:
                task = step.task
            else:
                print("Kein Vorschlag moeglich - bitte Nummer waehlen.")
                continue

            before = dataset_episodes(root)
            cmd = [
                sys.executable,
                str(HERE / "record_monitored.py"),  # = lerobot-record + Motor-Ueberwachung
                *env.robot_args(),
                "--teleop.type=so101_leader",
                f"--teleop.port={env.leader_port}",
                f"--teleop.id={env.leader_id}",
                "--display_data=false",  # Rerun-Fenster stuerzt hier ab -> live_view.py zeigt die Kameras
                "--play_sounds=false",
                f"--dataset.repo_id={repo_id}",
                f"--dataset.root={root}",
                "--dataset.no_stamp=true",
                f"--dataset.single_task={task}",
                f"--dataset.num_episodes={args.block}",
                f"--dataset.fps={env.fps}",
                f"--dataset.episode_time_s={args.episode_time}",
                f"--dataset.reset_time_s={args.reset_time}",
                "--dataset.push_to_hub=false",
                "--dataset.streaming_encoding=true",
                f"--resume={'true' if (root / 'meta').exists() else 'false'}",
            ]
            print(f"\n>>> Aufnahme: \"{task}\"  ({args.block} Episode(n))")
            print("    Episode endet NUR mit PFEIL RECHTS (Pfeil links = verwerfen + neu, Esc = Stopp).")
            if subprocess.run(cmd, env=os.environ | {"MONITOR_LOG": str(mon_log), "MONITOR_TASK": task,
                                                 "CONFIRM_RETURN": "1"}).returncode != 0:
                print("WARNUNG: lerobot-record mit Fehler beendet - bisher Gespeichertes bleibt erhalten.")
            with log.open("a") as f:
                f.write(f"{datetime.now():%F_%T},{task},{before},{dataset_episodes(root)}\n")
            for c in BLOCKS:  # Gedaechtnis: Klotz liegt jetzt auf seiner Farbflaeche / in der Box
                if task == task_square(c):
                    state.aside.add(c)
                if task == f"Put the {c} block into the box":
                    state.aside.discard(c)
                    state.stowed.add(c)
    finally:
        if mon_log.exists():
            from record_monitored import report

            text = report(mon_log)
            out = mon_log.with_name(mon_log.stem + "_bericht.txt")
            out.write_text(text + "\n")
            print("\n" + text + f"\n\nGespeichert: {out}\n            {mon_log}")


# --------------------------------------------------------------------------- run / Evaluation


def execute(step: Step, args: argparse.Namespace, env: Env | None) -> dict | None:
    """Teilaufgabe ausfuehren. Rueckgabe: Greif-Kontrolle {grasped, misses} (None = manuell/unbekannt)."""
    if args.manual:
        ask(f"[manuell] Bitte ausfuehren: {step.task}  -> Enter ")
        return None
    assert env is not None
    rec: list[str] = []
    if args.record:
        # Jeden Modell-Versuch als Episode (Videos beider Kameras + Gelenkwinkel) speichern
        root = Path(args.record)
        rec = [
            "--strategy.type=episodic",
            # lerobot-rollout verlangt Namen mit "rollout_" (nur der Name, der Ordner bleibt gleich)
            f"--dataset.repo_id=local/rollout_{root.name}",
            f"--dataset.root={root}",
            f"--dataset.single_task={step.task}",
            "--dataset.num_episodes=1",
            f"--dataset.episode_time_s={args.duration}",
            "--dataset.reset_time_s=0",
            f"--dataset.fps={env.fps}",
            "--dataset.push_to_hub=false",
            "--dataset.streaming_encoding=true",
            f"--resume={'true' if (root / 'meta').exists() else 'false'}",
        ]
    if args.dagger:
        # Korrektur-Modus: Modell faehrt; Leertaste = Pause (Leader wird zum Follower gefahren),
        # Tab = Korrektur mit dem Leader aufnehmen / beenden. Nur die Korrekturen werden gespeichert.
        root = Path(os.environ.get("DAGGER_ROOT", HERE / "datasets" / "sort_dagger"))
        rec = [
            "--strategy.type=dagger",
            "--strategy.keyboard.upload=f12",  # Standard ist ENTER = Upload zum Hugging Face Hub -> aus Versehen moeglich
            "--teleop.type=so101_leader",
            f"--teleop.port={env.leader_port}",
            f"--teleop.id={env.leader_id}",
            f"--dataset.repo_id=local/rollout_{root.name}",
            f"--dataset.root={root}",
            f"--dataset.single_task={step.task}",
            "--dataset.num_episodes=50",
            f"--dataset.fps={env.fps}",
            "--dataset.push_to_hub=false",
            "--dataset.streaming_encoding=true",
            f"--resume={'true' if (root / 'meta').exists() else 'false'}",
        ]
    cmd = [
        sys.executable,
        str(HERE / "rollout_smooth.py"),  # = lerobot-rollout + Glaettung gegen Zittern
        *(rec or ["--strategy.type=base"]),
        f"--interpolation_multiplier={args.interp}",
        *([f"--policy.n_action_steps={args.chunk}"] if args.chunk else []),
        *(["--inference.type=rtc"] if args.rtc else []),
        f"--policy.path={args.model}",
        *env.robot_args(),
        f"--task={step.task}",
        *([f"--rename_map={os.environ['SMOLVLA_RENAME']}"]
          if os.environ.get("SMOLVLA_RENAME") and '"type": "smolvla"' in (Path(args.model) / "config.json").read_text()
          else []),
        f"--duration={args.duration}",
        f"--fps={env.fps}",
        "--play_sounds=false",
    ]
    print(f">>> Modell: \"{step.task}\" ({args.duration} s)")
    if args.dagger:
        print("    LEERTASTE = Modell pausieren (Leader uebernimmt)  |  TAB = Korrektur aufnehmen an/aus  |  Esc = Stopp")
    report = Path("/tmp/grp4_grip.json")
    report.unlink(missing_ok=True)
    env_vars = {"SMOOTH_ALPHA": str(args.smooth), "GRIP_REPORT": str(report)}
    if getattr(args, "video_path", None):
        args.video_path.parent.mkdir(parents=True, exist_ok=True)
        env_vars["VIDEO_LOG"] = str(args.video_path)
    run_env = os.environ | env_vars
    if args.record and not args.dagger:
        # Der Tastatur-Listener von lerobot hoert sonst systemweit mit (pynput): jedes "n"/Pfeil rechts
        # irgendwo auf dem PC beendet die Episode, "q"/Esc die Aufnahme. Ohne Display nimmt er nur
        # Tasten im eigenen Terminal (oder gar keine, wenn die Eingabe umgeleitet ist).
        run_env.pop("DISPLAY", None)
        run_env.pop("WAYLAND_DISPLAY", None)
    args.key = None
    if args.until_key:
        code, args.key = run_until_key(cmd, run_env)
    else:
        code = subprocess.run(cmd, env=run_env).returncode
    if code != 0:
        print("WARNUNG: lerobot-rollout mit Fehler beendet")
    return grip_check.read_report(report)


UNTIL_KEY_MAX_S = 900  # Sicherheitsgrenze pro Versuch bei --until-key


def run_until_key(cmd: list[str], env: dict[str, str]) -> tuple[int, str | None]:
    """Modell laufen lassen, bis im Terminal f / n / a gedrueckt wird. Rueckgabe: (Exit-Code, Taste oder None)."""
    print("    f = FERTIG (geschafft)  |  n = nicht geschafft, neuer Versuch  |  a = ganzen Lauf ABBRECHEN   (ohne Enter)")
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    key = None
    # stdin gehoert hier uns; lerobot bekommt die DAgger-Tasten (Leertaste/Tab) ueber pynput
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL)
    try:
        tty.setcbreak(fd)
        termios.tcflush(fd, termios.TCIFLUSH)
        while proc.poll() is None:
            if not select.select([fd], [], [], 0.2)[0]:
                continue
            c = os.read(fd, 1).decode(errors="ignore").lower()
            if c in ("f", "n", "a") and key is None:
                key = c
                print(f"\n>>> Taste '{c}' - Arm faehrt zurueck und stoppt ...")
                proc.send_signal(signal.SIGINT)  # sauberes Ende wie nach Ablauf der Zeit
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        proc.wait()
    return proc.returncode, key


def log_outcome(root: Path, episode: int, task: str | None, ok: bool, grip: dict | None) -> None:
    """Ergebnis jedes aufgezeichneten Modell-Versuchs -> <datensatz>/outcome.csv
    (build_training_set.py --eval uebernimmt nur die Erfolge als neue Trainingsdaten)."""
    path = root / "outcome.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["episode", "task", "success", "grasped"])
        w.writerow([episode, task, int(ok), "" if grip is None else int(grip["grasped"])])


def log_grip(task: str, grip: dict, ok: bool) -> None:
    """Greif-Kontrolle pro Schritt -> results/<aufgabe>_grip.csv (Fehlgriff oder Ablagefehler?)."""
    path = HERE / "results" / f"{RESULT_PREFIX}_grip.csv"
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "task", "grasped", "misses", "success"])
        w.writerow([datetime.now().strftime("%Y%m%d_%H%M%S"), task, int(grip["grasped"]), grip["misses"], int(ok)])


def name_video(video: Path, outcome: str) -> None:
    if video.exists():
        video.rename(video.with_stem(f"{video.stem}_{outcome}"))


def run_once(run_id: int, args: argparse.Namespace, cfg: dict, env: Env | None, img_dir: Path, step_rows: list) -> dict:
    state = State()
    result = {"tower_built": False, "tower_ok": False, "completed": False, "steps": 0, "failed": 0, "help": 0}
    t0 = time.time()
    attempts: dict[str, int] = {}

    for _ in range(args.max_steps):
        scene = look(cfg)
        step = plan(scene, state)
        print(f"\nTurm: {' > '.join(scene.tower) or '-'}  Ziel: {' > '.join(state.order)}  -> {step.describe()}")

        if step.kind == "done":
            result["completed"] = True
            break
        if step.kind == "hold":
            result["tower_built"] = True
            print(f"Turm steht - {HOLD_SECONDS} s anschauen ...")
            time.sleep(HOLD_SECONDS)
            scene = look(cfg, img_dir / f"run{run_id:02d}_tower.jpg", "Turm", box=False)
            state.tower_ok = scene.tower == state.order
            result["tower_ok"] = state.tower_ok
            print(f"Turm-Pruefung: {scene.tower} -> {'OK' if state.tower_ok else 'FALSCH'}")
            if not state.tower_ok and ask("Turm nicht korrekt erkannt. Trotzdem abbauen? [j/N] ") != "j":
                break
            state.phase = "unbuild"
            continue
        if step.kind == "help":
            result["help"] += 1
            if ask(f"{step.reason}. Bitte von Hand korrigieren, Enter = weiter, a = abbrechen ") == "a":
                break
            continue

        key = step.task or ""
        attempts[key] = attempts.get(key, 0) + 1
        rec_root = Path(args.record) if getattr(args, "record", None) and not args.dagger and not args.manual else None
        eps_before = dataset_episodes(rec_root) if rec_root else 0
        if step.target == "box":
            state.confirmed.discard(step.color or "")
        # Video der Uebersichtskamera von jedem Versuch (fuer die Praesentation), Ergebnis kommt in den Namen
        what = f"{step.color}_{'box' if step.target == 'box' else 'feld'}"
        video = HERE / "results" / "videos" / img_dir.name / f"run{run_id:02d}_step{result['steps'] + 1:02d}_{what}.mp4"
        args.video_path = video
        grip = execute(step, args, env)
        key_pressed = getattr(args, "key", None)  # --until-key: f / n / a
        if key_pressed == "a":
            name_video(video, "abbruch")
            print("Lauf abgebrochen.")
            break
        result["steps"] += 1
        from_box = scene.location.get(step.color) == "box"  # dann nachher auch in die Box schauen
        img_path = img_dir / f"run{run_id:02d}_step{result['steps']:02d}.jpg"
        after = look(cfg, img_path, step.task,
                     box="check" if (from_box and step.target == "square") or step.target == "box" else False)
        ok = step_succeeded(step, after)
        if key_pressed:
            ok = key_pressed == "f"  # der Mensch entscheidet
            if ok and step.target == "square" and step.color:
                state.confirmed.add(step.color)
        elif step.target == "box" and cfg.get("_ask_box") and sys.stdin.isatty():
            # Box-Schritte bestaetigt der Mensch (Kamera sieht nicht in die Box)
            ok = ask(f"Ist der {step.color}-Klotz in der Box? Enter = ja, n = nein ") not in ("n", "nein")
        elif getattr(args, "judge", False) and step.task:
            import claude_judge

            ok = claude_judge.decide(step.task, ok, after.frame, cfg, img_path)  # type: ignore[attr-defined]
        if ok and step.target == "square" and step.color:
            state.aside.add(step.color)
        if ok and step.target == "box" and step.color:
            state.aside.discard(step.color)
            state.stowed.add(step.color)
        step_rows.append([run_id, result["steps"], step.task, attempts[key], int(ok)])
        if rec_root and dataset_episodes(rec_root) > eps_before:
            log_outcome(rec_root, dataset_episodes(rec_root) - 1, step.task, ok, grip)
        if grip is not None:
            log_grip(step.task, grip, ok)
            if not grip["grasped"]:
                print(f"[Greifer] kein Klotz gegriffen ({grip['misses']} Fehlgriff(e))"
                      + (" - Klotz evtl. geschoben statt gegriffen" if ok else " -> Fehlgriff, nicht Ablage"))
        if ok:
            attempts[key] = 0  # naechstes Mal wieder Versuch 1
        name_video(video, "OK" if ok else "nicht")
        print(f"Ergebnis: {'OK' if ok else 'NICHT geschafft'}")
        if not ok:
            result["failed"] += 1
            if attempts[key] > args.retries and not key_pressed:
                result["help"] += 1
                if ask(f"{args.retries} Wiederholungen ohne Erfolg. Von Hand korrigieren + Enter, a = abbrechen ") == "a":
                    break
                attempts[key] = 0

    result["order"] = ">".join(state.order)
    result["seconds"] = int(time.time() - t0)
    return result


def cmd_run(args: argparse.Namespace) -> None:
    if args.until_key:
        if not sys.stdin.isatty():
            sys.exit("--until-key braucht ein echtes Terminal (Tasten f / n / a).")
        args.duration = UNTIL_KEY_MAX_S
    cfg = vision_cfg(args)
    env = None if args.manual else Env()
    if not args.manual:
        model = Path(args.model)
        if (model / "checkpoints" / "last" / "pretrained_model").is_dir():
            model = model / "checkpoints" / "last" / "pretrained_model"
        if not (model / "config.json").exists():
            sys.exit(f"Kein Modell in {model}")
        args.model = str(model)
    name = "manuell" if args.manual else Path(args.model).as_posix().split("/checkpoints/")[0].split("/")[-1]

    res_dir = HERE / "results"
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    if args.record == "auto":
        args.record = str(HERE / "datasets" / "eval" / f"{name}_{stamp}")
    if args.record:
        print(f"Aufzeichnung der Modell-Versuche -> {args.record}")
    img_dir = res_dir / "images" / f"{name}_{args.condition}_{stamp}"
    runs_csv, steps_csv = res_dir / f"{RESULT_PREFIX}_runs.csv", res_dir / f"{RESULT_PREFIX}_steps.csv"
    res_dir.mkdir(parents=True, exist_ok=True)
    fields = ["time", "model", "condition", "run", "order", "tower_built", "tower_ok", "completed",
              "steps", "failed", "help", "seconds"]  # fmt: skip
    if not runs_csv.exists():
        runs_csv.write_text(",".join(fields) + "\n")
    if not steps_csv.exists():
        steps_csv.write_text("time,model,condition,run,step,task,attempt,success\n")

    results = []
    for run_id in range(1, args.runs + 1):
        if ask(f"\n===== Lauf {run_id}/{args.runs}: {START_HINT}, Enter (q = Ende) ") == "q":
            break
        step_rows: list = []
        r = run_once(run_id, args, cfg, env, img_dir, step_rows)
        results.append(r)
        with runs_csv.open("a") as f:
            csv.writer(f).writerow([stamp, name, args.condition, run_id] + [r[k] for k in fields[4:]])
        with steps_csv.open("a") as f:
            csv.writer(f).writerows([[stamp, name, args.condition, *row] for row in step_rows])
        print(f"Lauf {run_id}: komplett {'ja' if r['completed'] else 'nein'}, Eingriffe {r['help']}")

    if results:
        n = len(results)
        print(f"\n===== Auswertung {name} / {args.condition} ({n} Laeufe) =====")
        for key, label in SUMMARY:
            k = sum(bool(r[key]) for r in results)
            print(f"  {label:<14} {k}/{n} ({100 * k / n:.0f} %)")
        k = sum(r["completed"] and r["help"] == 0 for r in results)
        print(f"  {'ohne Eingriff':<14} {k}/{n} ({100 * k / n:.0f} %)")
        print(f"Details: {runs_csv}, {steps_csv}, Bilder: {img_dir}")


# --------------------------------------------------------------------------- CLI


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plan")
    pl.add_argument("--no-wrist", action="store_true", help="nicht mit der Greifer-Kamera in die Box schauen")
    pl.add_argument("--phase", choices=["build", "unbuild"], default="build")

    r = sub.add_parser("record")
    r.add_argument("--no-wrist", action="store_true", help="nicht mit der Greifer-Kamera in die Box schauen")
    r.add_argument("--block", type=int, default=1, help="Episoden pro Aufnahme-Block (gleiche Teilaufgabe)")
    r.add_argument("--episode-time", type=float, default=600,
                   help="Sekunden; Standard 600 = Episode endet praktisch nur mit Pfeil rechts")
    r.add_argument("--reset-time", type=float, default=10)

    ru = sub.add_parser("run")
    ru.add_argument("--no-wrist", action="store_true", help="nicht mit der Greifer-Kamera in die Box schauen")
    ru.add_argument("--model", help="Trainiertes Modell (outputs/<name>)")
    ru.add_argument("--manual", action="store_true", help="Ohne Modell: ihr fuehrt die Schritte aus")
    ru.add_argument("--runs", type=int, default=10)
    ru.add_argument("--until-key", action="store_true",
                    help="keine feste Zeit: laeuft, bis ihr f (fertig), n (neuer Versuch) oder a (abbrechen) drueckt")
    ru.add_argument("--duration", type=float, default=20, help="Sekunden pro Teilaufgabe")
    ru.add_argument("--retries", type=int, default=2, help="Wiederholungen pro Schritt vor Eingriff")
    ru.add_argument("--max-steps", type=int, default=25)
    ru.add_argument("--condition", default="normal", help="Bezeichnung fuer Robustheitstests")
    ru.add_argument("--smooth", type=float, default=0.35,
                    help="Glaettung gegen Zittern: 1 = aus, 0.35 = Standard, kleiner = ruhiger/traeger")
    ru.add_argument("--interp", type=int, default=2,
                    help="Zwischenschritte pro Modell-Aktion (LeRobot interpolation_multiplier), 1 = aus")
    ru.add_argument("--judge", action="store_true",
                    help="Claude prueft nach jedem Schritt das Kamerabild (braucht Internet + ant auth login)")
    ru.add_argument("--chunk", type=int, default=None,
                    help="Aktionen pro Modell-Vorhersage ausfuehren, bevor neu geschaut wird (SmolVLA: Std. 50 = "
                         "1.7 s blind). Kleiner, z. B. 15-25 = reagiert auf verrutschte Kloetze, greift genauer")
    ru.add_argument("--rtc", action="store_true", help="Real-Time Chunking: weichere Uebergaenge zwischen Aktions-Bloecken")
    ru.add_argument("--dagger", action="store_true",
                    help="Korrektur-Modus: bei Fehlern mit dem Leader eingreifen -> datasets/felder_dagger")
    ru.add_argument("--record", nargs="?", const="auto", default=None,
                    help="Modell-Versuche als Video-Datensatz speichern (Standard: datasets/eval/<modell>_<zeit>)")

    args = p.parse_args()
    if args.cmd == "run" and not args.manual and not args.model:
        p.error("run braucht --model (oder --manual)")
    {"plan": cmd_plan, "record": cmd_record, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
