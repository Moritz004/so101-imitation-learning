# SO-101 Imitation Learning (Robotics HS26, Station K2)

Pick-and-Place mit dem 6-Achs-Roboter **SO-101** und der **LeRobot**-Plattform von Hugging Face.
Aufgabenstellung: [Aufgabe-ImitationLearning.md](Aufgabe-ImitationLearning.md)
(Quelle: https://gitlab.com/robo-hslu/manipulator-lab).

## Aufgaben

| Nr. | Aufgabe | Status |
|-----|---------|--------|
| 1 | Arbeitsraum definieren und gestalten (Kameras, Follower) | Stand nachtragen |
| 2 | Kalibrierung Leader/Follower, Teleoperation | Stand nachtragen |
| 3 | ca. 50 Demonstrationen aufzeichnen | Stand nachtragen |
| 4 | Training (ACT / Diffusion Policy), 10 Testläufe, Erfolgsquote | Stand nachtragen |

## Ordner

| Ordner | Inhalt |
|--------|--------|
| `setup/` | Port- und Kamera-Setup ([DefinePorts.md](setup/DefinePorts.md)), udev-Regeln, Kalibrierungsdateien |
| `scripts/` | eigene Skripte und die genauen `lerobot-*`-Befehle (Teleop, Record, Train, Eval); Code Gruppe 4: [`scripts/grp4/`](scripts/grp4/README.md) |
| `docs/` | Notizen, Resultate, Erfolgsquote, Begründung Modellwahl |
| `media/` | Fotos und kurze Videos für die Präsentation (je Datei unter 50 MB) |

## Synchronisieren Schul-PC und Laptop

Grundregel: **vor dem Arbeiten `pull`, nach dem Arbeiten `push`.**

### Einmalig auf dem Schul-PC

```bash
git clone https://github.com/Moritz004/so101-imitation-learning.git
cd so101-imitation-learning
git config user.name "Name"
git config user.email "<eigene GitHub-noreply-Adresse>"   # nicht die private Mail, Repo ist öffentlich
```

Klonen geht ohne Login (Repo ist öffentlich). Für `git push` verlangt GitHub ein Login:
Benutzername plus **Personal Access Token** (nicht das Passwort). Token erstellen unter
GitHub > Settings > Developer settings > Fine-grained tokens, nur für dieses Repo,
Berechtigung *Contents: Read and write*, kurze Laufzeit. Auf einem geteilten Schul-PC das
Token **nicht dauerhaft speichern** und nach Projektende löschen.

### Arbeiten

```bash
git pull                      # Stand holen
# ... arbeiten ...
git add -A
git commit -m "Was gemacht"
git push                      # Stand hochladen
```

Bei einem Konflikt (beide Seiten haben dieselbe Datei geändert): `git pull` meldet die Datei,
Konfliktmarker `<<<<<<<` / `>>>>>>>` von Hand auflösen, dann `git add` und `git commit`.

## Grosse Daten (Datensätze, Modelle)

Datensätze (Parquet + Videos) und Checkpoints sind viel grösser als das GitHub-Limit
(100 MB pro Datei) und sind deshalb in `.gitignore` ausgeschlossen. Dafür den
**Hugging Face Hub** nutzen, den LeRobot direkt unterstützt:

```bash
hf auth login        # Token mit Schreibrecht (ältere Versionen: huggingface-cli login)
# Datensatz beim Aufnehmen hochladen
lerobot-record ... --dataset.repo_id=<hf-user>/so101_pickplace --dataset.push_to_hub=true
# Modell nach dem Training hochladen
lerobot-train ... --policy.repo_id=<hf-user>/so101_act --policy.push_to_hub=true
```

Auf dem Laptop lädt LeRobot Datensatz und Modell dann über die `repo_id`.
Im Git nur die `repo_id`s und die verwendeten Befehle in `scripts/` festhalten.
