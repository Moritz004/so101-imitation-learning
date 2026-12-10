# Projekt-Log SO-101 Imitation Learning

| Aufgabe | Status |
|---------|--------|
| 1 Arbeitsraum | Stand nachtragen |
| 2 Kalibrierung, Teleop | Stand nachtragen |
| 3 Daten (ca. 50 Episoden) | Stand nachtragen |
| 4 Training, Evaluation | Stand nachtragen |

## 10.12.2026: Repo für Sync Schul-PC / Laptop

- Öffentliches GitHub-Repo angelegt, damit der Stand vom Schul-PC auf den Laptop kommt.
- Entscheid: Code, Befehle, Notizen, Resultate ins Git; Datensätze und Checkpoints auf den
  Hugging Face Hub (GitHub-Limit 100 MB pro Datei, LeRobot lädt direkt per `repo_id`).
  Alternative Git LFS verworfen: knappes Gratis-Kontingent, Datensätze wachsen schnell.
- Commits mit GitHub-noreply-Adresse, damit keine private Mail öffentlich wird.

## 10.12.2026: Code von Gruppe 4 eingecheckt

- `scripts/grp4/`: kompletter Code (Kalibrier-Werkzeuge, HSV-Bilderkennung mit GUI, Planer,
  Aufnahme mit Motor-Monitoring, Training, autonomer Ablauf). Übersicht: `scripts/grp4/README.md`,
  alle Befehle: `scripts/grp4/befehle.txt`.
- Aktuelle Aufgabe: Farbsortierung (Klötze vom Tisch auf ihre Farbfläche, danach in die Box),
  `sort.py` / `record_sort.sh` / `run_sort.sh`. Vorversion Turmbau: `tower.py`.
- Kalibrierungen Leader/Follower: `setup/calibration/grp4_*.json`.
- Datensatz `datasets/sort` (22 Episoden) und Modelle liegen nur lokal auf dem Schul-PC (nicht im Git).
- Der Ordner erwartet, als `grp4/` im LeRobot-Repo zu liegen (`common.sh` aktiviert `../.venv`).
