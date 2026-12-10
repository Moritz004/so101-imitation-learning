# Anleitung für einen Claude-Agenten: Präsentation „grp4 – Farbsortierung mit dem SO-101“

Du sollst aus diesem Ordner (`/home/robo_student/lerobot/grp4`) eine **Präsentation auf Deutsch** für die
Laborübung „Imitation Learning“ erstellen: Ablauf, was implementiert wurde, welche Probleme es gab
und wie sie gelöst wurden, Modellwahl, Ergebnisse.

## Regeln
- **Keine Zahlen erfinden.** Alle Ergebnisse (Erfolgsquoten, Anzahl Demos, Trainingsverlust) aus den
  unten genannten Dateien lesen. Fehlt etwas (z. B. autonome Läufe noch nicht gemacht), auf der Folie
  als „offen“ kennzeichnen.
- Sprache: Deutsch, kurz und verständlich (Publikum: Mitstudierende + Dozent).
- Bilder aus `results/` verwenden (siehe „Bildmaterial“), keine Bilder von Personen.
- Vor dem Erstellen den Stand prüfen: `cat datasets/sort_tasks.csv`, `cat results/sort_runs.csv`,
  `ls outputs/`, und die Aufgabenstellung `Aufgabe-ImitationLearning.md` lesen.

## Vorgeschlagene Gliederung (ca. 12–15 Folien)
1. Titel, Gruppe 4
2. Aufgabenstellung (aus `Aufgabe-ImitationLearning.md`, 4 Teilaufgaben)
3. Unsere Aufgabe: **Farbsortierung + Verstauen** (siehe unten), Foto des Aufbaus (`results/plan.jpg`)
4. Weg dorthin: grp3-Pick-and-Place → Idee Turmbau → Vereinfachung (mit Begründung)
5. Hardware & Aufbau: SO-101 Leader/Follower, 2 Kameras (Übersicht + Greifer), Blatt mit Farbflächen, blaue Box
6. Kalibrierung & Teleoperation: Probleme und eigene Werkzeuge (Tabelle „Probleme und Lösungen“)
7. Systemarchitektur: Planer + Bilderkennung + Modell (Diagramm, siehe unten)
8. Bilderkennung (HSV): Zonen, Kreide-Problem, Gedächtnis statt Kamera auf den Farbflächen
9. Datenaufnahme: Ablauf einer Episode, Monitor, sanftes Zurückfahren, Anzahl Demos pro Teilaufgabe
10. Modellwahl: SmolVLA vs. ACT vs. Diffusion (Tabelle unten)
11. Training: Schritte, Dauer, Loss-Verlauf (aus `outputs/<name>.log`)
12. Evaluation: Erfolgsquote aus `results/sort_runs.csv` / `results/sort_steps.csv` (pro Teilaufgabe)
13. Probleme & Lessons Learned
14. Fazit & Ausblick

## Die Aufgabe (aktueller Stand)
Drei Klötze (**grün, orange, gelb**) liegen verstreut auf dem Tisch.
1. **Sortieren:** jeder Klotz auf die Farbfläche seiner Farbe (mit Kreide gemalte Rechtecke auf einem Blatt).
2. **Verstauen:** danach jeder Klotz von seiner Fläche in die blaue Box.

Aufgeteilt in **6 Teilaufgaben**, jede ist eine eigene kurze Episode mit eigenem Task-Text:
- `Put the <farbe> block on the <farbe> square` (3×)
- `Put the <farbe> block into the box` (3×)

### Entwicklungsgeschichte (für Folie 4)
| Phase | Idee | Warum verworfen / geändert |
|---|---|---|
| 1 | grp3-Daten übernommen (grüner Klotz in blauen Behälter) | nur Ausgangspunkt |
| 2 | Farbsortierung mit HSV-Maske | erweitert zur Turm-Idee |
| 3 | **Turm bauen**: Klötze aus der Box, Reihenfolge abhängig vom Box-Inhalt (verdeckte Klötze erst wegräumen), 5 s anschauen, abbauen | funktionierte im Probelauf von Hand komplett (7/7 Schritte), aber sehr aufwendig; der Arm stürzte beim Aufnehmen ab (später als Abschalten am Episodenende erkannt); schwarzer Klotz wurde von der Kamera nicht erkannt → entfernt |
| 4 | **Vereinfachung: Sortieren + Verstauen** | weniger Teilaufgaben-Varianten, kurze Wege nah am Roboter, robustere Erkennung |

Der Turm-Code ist noch vorhanden (`tower.py`, `record_tower.sh`, `run_tower.sh`, Ergebnisse in
`results/tower_*.csv`, Bilder in `results/images/manuell_normal_20261204_112955/`) – kann als
„Zwischenstand / Ausblick“ gezeigt werden.

## Systemarchitektur (für Folie 7)
```
Übersichtskamera ──► vision.py (HSV) ──► „welche Klötze liegen noch auf dem Tisch?“
                                              │
Gedächtnis (welche Klötze sortiert/verstaut) ─┤
                                              ▼
                                 sort.py (Planer, Zustandsmaschine)
                                              │  wählt nächste Teilaufgabe = Task-Text
                                              ▼
                     SmolVLA-Modell (Kameras + Gelenkwinkel + Text) ──► Follower-Arm
                                              │
                Erfolgskontrolle: Übersicht (nicht mehr auf dem Tisch),
                Greifer-Kamera über der Box (Klotz in der Box?)
```
- **Planer** (`sort.py`, nutzt die Maschinerie aus `tower.py`): entscheidet, welche Teilaufgabe als
  Nächstes dran ist, prüft danach per Kamera den Erfolg, wiederholt bis zu 2× und bittet sonst um Hilfe.
- **Modell** führt jeweils nur EINE kurze Teilaufgabe aus. Vorteil: kurze Episoden, einfacher zu lernen,
  Fehler lassen sich einer Teilaufgabe zuordnen.

## Bilderkennung (für Folie 8)
- HSV-Farbmasken pro Farbe, kalibriert mit einer eigenen GUI (`python vision.py calibrate`):
  Live-Bild, Regler, Rechtsklick übernimmt Farbe, Zonen per Maus ziehen, Schritt-für-Schritt-Anleitung.
- Zonen: `workspace` (blendet Raum/Hintergrund aus), `tower`, `square_<farbe>` (Farbflächen).
- **Kreide-Problem:** Die gelbe/orange Kreidefläche sieht für die Kamera wie ein Klotz aus (gleich groß
  oder größer). Lösung: Farbflächen werden ausgeblendet; der Planer merkt sich, was er dorthin gelegt
  hat („Gedächtnis“). Ein Klotz, der nicht mehr auf dem Tisch und nicht verstaut ist, gilt als einsortiert.
- **Greifer-Kamera** (`look.py`): Arm fährt in eine gespeicherte „Schau-Position“ über der Box. Von oben
  ist ein Klotz 4–20× größer im Bild als in der Übersicht (z. B. gelb 2111 px statt 100–266 px).
  Beim Turm wurde damit erkannt, welcher Klotz oben liegt; bei der Sortierung nur noch zur Kontrolle
  nach dem Verstauen.
- Turm-Erkennung: oberer Klotz verdeckt den unteren (Kamera schaut schräg) → schon 15 % der
  Referenzfläche zählen als „vorhanden“ (behob eine Endlosschleife im Probelauf).
- Konfiguration: `vision_config.json` (Übersicht), `vision_wrist.json` (Greifer), `look_pose.json`.

## Probleme und Lösungen (für Folien 6 und 13)
| Problem | Ursache | Lösung / Werkzeug |
|---|---|---|
| Arme nicht gefunden | USB-Umschalter (geteilt mit anderer Gruppe) auf falschem Eingang | auf IN1; `common.sh` prüft Geräte und warnt |
| Kameras vertauscht | udev-Namen nach Umstecken | feste Namen `/dev/top_camera`, `/dev/wrist_camera` (USB-Port) |
| Kalibrierung brach ab („same min and max“) | gepuffertes Enter beendete die Aufnahme sofort | `calibrate_arm.py`: Eingabepuffer leeren, Live-Anzeige MIN/MAX, Überlauf-Warnung |
| Gelenkbereich übergelaufen (0/4095) | Gelenk über den Nullpunkt gedreht | Werte aus grp3 übernommen, Überlauf-Erkennung |
| Handgelenk-Drehung bei ±180° | Homing in falscher Haltung | `fix_wrist_roll.py` |
| Ellbogen-Überlast, Bereich zu klein | Bereich nur teilweise abgefahren | `fix_ranges.py` (Bereiche nur vergrößern) |
| Teleop „tut nichts“ | andere Gruppe hatte ihre Kalibrierung in die Motoren geschrieben | `apply_calibration.py` schreibt automatisch die eigene vor jedem Start |
| Follower zeigt 45° schräg | Bereich nicht symmetrisch um „geradeaus“ | `fix_zero.py` |
| Schwarzer Klotz nicht erkannt | HSV kann Schwarz kaum von Schatten trennen | Schwarz entfernt |
| Arm stürzt beim Aufnehmen ab | LeRobot schaltet am Episodenende die Motoren kraftlos | `record_monitored.py`: Ruheposition beim Start merken, am Ende sanft zurückfahren (nach Bestätigung), Motor-Monitoring mit Bericht |
| Kamerabild der Greiferkamera gedreht | Drehung aus grp3-Konfiguration | Drehung entfernt, alte Demos aussortiert |
| Kreide = Klotz | gefüllte Farbflächen | Flächen ausblenden + Gedächtnis |

## Datenaufnahme (für Folie 9)
- `./record_sort.sh`: Planer schlägt die Teilaufgabe vor → Enter → Vorführen mit dem Leader →
  **Pfeil rechts** beendet die Episode → Enter → Follower fährt sanft in die Ruheposition.
- Nichts passiert ohne Bestätigung; Pfeil links verwirft eine Episode.
- Motor-Monitoring während jeder Aufnahme: `results/monitor/record_*_bericht.txt` (Last, Spannung,
  Ausfälle pro Gelenk).
- Anzahl Demos pro Teilaufgabe: aus `datasets/sort_tasks.csv` zählen (Spalten before/after);
  Gesamtzahl in `datasets/sort/meta/info.json` (`total_episodes`, `total_frames`, fps 30).
- Ziel laut Planung: ~25 pro Teilaufgabe (~150 gesamt); Aufgabenstellung nennt ~50 für EINE Aufgabe.

## Modellwahl (für Folie 10)
| | **SmolVLA** (gewählt) | ACT | Diffusion Policy |
|---|---|---|---|
| Typ | Vision-Language-Action, vortrainiert (~450 M Parameter, SmolVLM2 + Action-Expert) | Transformer + CVAE, von Grund auf | Diffusionsmodell, von Grund auf |
| Versteht Task-Text | **ja** → EIN Modell für alle 6 Teilaufgaben, Planer steuert per Text | nein | nein |
| Datenbedarf | gering dank Vortraining (auf SO-100/101-Community-Daten) | ~50 Demos pro Aufgabe | eher mehr |
| Training | ~20k Schritte, auf RTX 5070 Ti einige Stunden | schnell (~1–2 h) | langsam (50k+ Schritte) |
| Einsatz hier | passt direkt zum Planer | bräuchte 6 Modelle (eins pro Teilaufgabe) oder Task als Zusatz-Eingang | wie ACT |

Begründung: Der Planer zerlegt die Aufgabe in Teilaufgaben, die sich nur durch die Farbe unterscheiden.
Ein sprachgesteuertes Modell kann alle mit einem Datensatz lernen und Wissen zwischen ihnen teilen
(gleiche Greifbewegung, anderes Ziel). ACT ist die naheliegende Alternative (Aufgabenstellung nennt es,
schnelles Training, sehr gute Ergebnisse bei Einzelaufgaben); für einen Vergleich kann man ACT auf einer
einzelnen Teilaufgabe trainieren. Details/Stand siehe `outputs/` und die Notizen unten.

## Training & Evaluation (für Folien 11–12)
- Training: `./train.sh --dataset datasets/sort --name <name> [--policy act] [--steps N]`
  → Modell in `outputs/<name>/checkpoints/last/pretrained_model`, Log in `outputs/<name>.log`
  (Loss-Werte daraus für ein Diagramm extrahieren: Zeilen mit `loss:`).
- Evaluation: `./run_sort.sh --model outputs/<name>` (10 Läufe) →
  `results/sort_runs.csv` (pro Lauf: komplett ja/nein, Schritte, Fehlschläge, Eingriffe, Dauer),
  `results/sort_steps.csv` (pro Schritt: Teilaufgabe, Versuch, Erfolg) → Erfolgsquote pro Teilaufgabe.
- Zeilen mit `model = manuell` sind Probeläufe ohne Modell (Planer-Test), **nicht** als Modellergebnis werten.

## Bildmaterial
| Datei | Inhalt |
|---|---|
| `results/plan.jpg` | Übersichtskamera mit erkannten Klötzen, Zonen, Box |
| `results/images/manuell_normal_20261204_115631/` | Probelauf Sortieren (Schritt für Schritt, inkl. Blick in die Box `*_box.jpg`) |
| `results/images/manuell_normal_20261204_112955/run01_tower.jpg` | erkannter Turm grün > gelb > orange (Turm-Phase) |
| `results/look_test.jpg`, `results/plan_box.jpg` | Greifer-Kamera von oben in die Box (frei/verdeckt) |

## Dateien im Überblick
| Datei | Zweck |
|---|---|
| `config.sh`, `common.sh` | Ports, Kameras, Datensatz; Geräteprüfung |
| `teleop.sh`, `calibrate_arm.py`, `apply_calibration.py`, `fix_*.py`, `arm_check.py` | Kalibrierung & Teleoperation |
| `vision.py` | HSV-Erkennung + Kalibrier-GUI |
| `look.py` | Schau-Position, Greifer-Kamera über der Box |
| `sort.py`, `record_sort.sh`, `run_sort.sh` | **Sortier-Aufgabe**: Planer, Aufnahme, autonomer Lauf |
| `tower.py`, `record_tower.sh`, `run_tower.sh` | Turm-Aufgabe (Vorversion) + gemeinsame Maschinerie |
| `record_monitored.py`, `teleop_monitor.py` | Motor-Monitoring, sanftes Zurückfahren |
| `train.sh` | Training (SmolVLA / ACT / Diffusion) |
| `befehle.txt` | alle Befehle zum Kopieren |
