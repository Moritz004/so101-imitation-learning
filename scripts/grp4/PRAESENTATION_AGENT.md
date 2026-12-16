> **Seit 14.12.2026:** Alle bisherigen Daten liegen unter `old/`. Pfade wie `datasets/sort`, `results/...` oder
> `outputs/...` in dieser Datei meinen `old/datasets/sort`, `old/results/...`, `old/outputs/...`.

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
  `cat results/judge.csv`, `ls outputs/`, und die Aufgabenstellung `Aufgabe-ImitationLearning.md` lesen.
- Viele Verbesserungen (Abschnitt „Robustheit & Stabilisierung“) sind implementiert, aber evtl. noch nicht
  am Roboter ausgewertet. Nur als Ergebnis darstellen, wenn es Daten dazu gibt (z. B. Läufe mit `--chunk`
  oder `--judge` in `results/`); sonst als „implementiert, Auswertung offen“ kennzeichnen.

## Vorgeschlagene Gliederung (ca. 14–17 Folien)
1. Titel, Gruppe 4
2. Aufgabenstellung (aus `Aufgabe-ImitationLearning.md`, 4 Teilaufgaben)
3. Unsere Aufgabe: **Farbsortierung + Verstauen** (siehe unten), Foto des Aufbaus (`results/plan.jpg`)
4. Weg dorthin: grp3-Pick-and-Place → Idee Turmbau → Vereinfachung (mit Begründung)
5. Hardware & Aufbau: SO-101 Leader/Follower, 2 Kameras (Übersicht + Greifer), Blatt mit Farbflächen, blaue Box
6. Kalibrierung & Teleoperation: Probleme und eigene Werkzeuge (Tabelle „Probleme und Lösungen“)
7. Systemarchitektur: Planer + Bilderkennung + Modell (Diagramm, siehe unten)
8. Bilderkennung (HSV): Zonen, Kreide-Problem, Gedächtnis statt Kamera auf den Farbflächen,
   Licht-Ausgleich + Farb-Nachführung
9. Datenaufnahme: Ablauf einer Episode, Monitor, feste Ruheposition, Anzahl Demos pro Teilaufgabe,
   Datensatz-Prüfung (Ausreisser über mehrere Aufnahmetage)
10. Modellwahl: SmolVLA vs. ACT vs. Diffusion (Tabelle unten)
11. Training: Schritte, Dauer, Loss-Verlauf (aus `outputs/<name>.log`), Bild-Augmentation
12. Robustheit & Stabilisierung im autonomen Lauf: Glättung, kürzere Aktions-Blöcke, DAgger
13. Claude als Schiedsrichter: Erfolgskontrolle per Bild, Vergleich mit HSV (`results/judge.csv`)
14. Evaluation: Erfolgsquote aus `results/sort_runs.csv` / `results/sort_steps.csv` (pro Teilaufgabe)
15. Probleme & Lessons Learned
16. Fazit & Ausblick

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
Übersichtskamera ──► Licht-Ausgleich ──► vision.py (HSV) ──► „welche Klötze liegen noch auf dem Tisch?“
                                              │
Gedächtnis (welche Klötze sortiert/verstaut) ─┤
                                              ▼
                                 sort.py (Planer, Zustandsmaschine)
                                              │  wählt nächste Teilaufgabe = Task-Text
                                              ▼
                     SmolVLA-Modell (Kameras + Gelenkwinkel + Text) ──► Follower-Arm
                                              │
                Erfolgskontrolle: Übersicht (nicht mehr auf dem Tisch),
                Greifer-Kamera über der Box (Klotz in der Box?),
                optional Claude als Schiedsrichter (--judge, entscheidet bei Uneinigkeit)
```
- **Planer** (`sort.py`, nutzt die Maschinerie aus `tower.py`): entscheidet, welche Teilaufgabe als
  Nächstes dran ist, prüft danach per Kamera den Erfolg, wiederholt bis zu 2× und bittet sonst um Hilfe.
- **Modell-Ausführung** (`rollout_smooth.py` = `lerobot-rollout` + Glättung): siehe „Robustheit & Stabilisierung“.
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
- **Licht-Ausgleich** (gegen anderes Licht an anderen Tagen): Ein Stück weisses Papier liegt fest im Bild
  (Zone `white`, ohne sie dient `workspace` als Referenz). Beim Kalibrieren wird seine Farbe gespeichert;
  vor jeder Erkennung wird das Bild pro Farbkanal so verstärkt, dass das Papier wieder gleich aussieht.
  Das gleicht Helligkeit und Farbstich aus (Faktor begrenzt auf 0.6–1.7). `python vision.py detect` zeigt
  den aktuellen Faktor. Test mit künstlichen Bildern: bei dunklerem, gelblichem Licht wurde Grün ohne
  Ausgleich nicht mehr erkannt, mit Ausgleich alle drei Klötze.
- **Farb-Nachführung:** Wird ein Klotz sicher erkannt, wandert sein Farbbereich langsam zur gemessenen
  Farbe (max. 3 Hue-Stufen, nur im laufenden Programm, `"adapt_hue": 0` = aus).
- **Orange/Gelb überlappten** in der Kalibrierung (H 1–17 und 16–32): ein Pixel zählte als beide Farben.
  Überlappende Bereiche werden jetzt in der Mitte getrennt.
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
| Rerun-Kamerafenster stürzt ab und blockiert die Aufnahme | Rerun unter Wayland/NVIDIA | eigenes Live-Fenster `live_view.py` |
| Follower startete nicht in Ruhe → Demos beginnen mit Hin-und-her | keine feste Ausgangsstellung | feste Ruheposition (`set_rest_pose.py`, `rest_pose.json`), Anfang schlechter Episoden abschneiden (`trim_episodes.py`, auch `auto`) |
| Arm zittert im autonomen Lauf | Modell-Befehle springen zwischen Vorhersagen | Glättung (EMA, `--smooth`), Zwischenschritte (`--interp`), optional Real-Time Chunking (`--rtc`) |
| Greifen ungenau, verrutschter Klotz wird nicht korrigiert | SmolVLA führt 50 Aktionen (≈1.7 s) „blind“ aus | `--chunk 15–25`: Modell schaut öfter neu hin |
| HSV beurteilt Erfolg falsch (Kreide, Verdeckung) | Farbmaske kennt keinen Zusammenhang | Claude als Schiedsrichter (`--judge`) |
| Aufnahmen an mehreren Tagen: Kamera/Licht/Flächen leicht anders | Aufbau nicht exakt reproduzierbar | Datensatz-Prüfung `clean_dataset.py check`, Bild-Augmentation im Training, Licht-Ausgleich in der Erkennung |
| Orange und Gelb werden verwechselt | Farbbereiche überlappten | Bereiche in der Mitte trennen |

## Datenaufnahme (für Folie 9)
- `./record_sort.sh`: Planer schlägt die Teilaufgabe vor → Enter → Vorführen mit dem Leader →
  **Pfeil rechts** beendet die Episode → Enter → Follower fährt sanft in die Ruheposition.
- Nichts passiert ohne Bestätigung; Pfeil links verwirft eine Episode.
- Motor-Monitoring während jeder Aufnahme: `results/monitor/record_*_bericht.txt` (Last, Spannung,
  Ausfälle pro Gelenk).
- Anzahl Demos pro Teilaufgabe: aus `datasets/sort_tasks.csv` zählen (Spalten before/after);
  Gesamtzahl in `datasets/sort/meta/info.json` (`total_episodes`, `total_frames`, fps 30).
- Ziel laut Planung: ~25 pro Teilaufgabe (~150 gesamt); Aufgabenstellung nennt ~50 für EINE Aufgabe.
- **Feste Ruheposition:** Jede Episode startet und endet in derselben gespeicherten Stellung
  (`rest_pose.json`). Episoden, die nicht in Ruhe begannen: `python trim_episodes.py datasets/sort auto`.
- **Datensatz prüfen und bereinigen** (`clean_dataset.py`), wichtig weil an mehreren Tagen aufgenommen wurde.
  `check` vergleicht jede Episode mit den anderen derselben Teilaufgabe und markiert Ausreisser:
  Start nicht in Ruhe, Endstellung weicht ab (Fläche/Box stand woanders), ungewöhnlich lang, unruhige Hand,
  Messsprünge, **Übersichtskamera verschoben** (Bildvergleich per Phasenkorrelation), anderes Licht.
  `fix` lässt gewählte Episoden weg und glättet die Leader-Befehle (Median gegen Sprünge, Gauss ohne
  Verzögerung gegen Zittern; Greifer nur leicht). Bilder und gemessene Gelenkwinkel bleiben unverändert.
  Grundsatz für die Folie: **Positionen nicht „angleichen“** – das Modell lernt Bild → Bewegung; andere
  Klotz-Positionen sind erwünschte Vielfalt. Nur echte Fehler weglassen, Kamera-/Lichtunterschiede
  über Augmentation abfangen.
- **Trainingsdaten verstärken** (`build_training_set.py`, baut aus allen Quellen einen Trainings-Datensatz,
  Herkunft jeder Episode in `<datensatz>/quellen.json` → daraus die Zusammensetzung für eine Folie zählen):
  1. **Erfolgreiche Modell-Versuche** aus Testläufen mit `--record` (nur Erfolg + gegriffen laut `outcome.csv`).
  2. **DAgger-Korrekturen** (siehe unten).
  3. **Farbtausch** für die Box-Aufgaben: Quell- und Ziel-Klotz tauschen im Bild ihre Farbe (HSV-Maske,
     Kreide-Linien bleiben), Task-Text wird angepasst → aus 1 Box-Episode werden 3. Nur Box-Aufgaben,
     weil dort das Ziel für jede Farbe gleich ist. Vorschau: `results/build_preview/`.
  4. **grp3-Daten** mit eigenem Task-Text; Gelenkwinkel werden von der grp3- auf unsere Kalibrierung
     umgerechnet (sonst stimmen die Winkel nicht überein).
  5. **Tempo-Variation**: jede Episode zusätzlich mit 0.8× / 1.2× Geschwindigkeit.
  Spiegeln wurde verworfen: Die Farbflächen liegen nicht symmetrisch, das Modell lernte falsche Ziele.
- **DAgger / Korrektur-Daten:** `./run_sort.sh --model ... --dagger`: Das Modell fährt, bei Fehlern
  Leertaste = Pause, Tab = Korrektur mit dem Leader aufnehmen → `datasets/sort_dagger`. So entstehen
  gezielt Demos genau für die Situationen, in denen das Modell versagt.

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
- **Bild-Augmentation** ist Standard (`--no-aug` schaltet ab): Helligkeit, Kontrast, Sättigung (0.7–1.3),
  Schärfe, Drehung ±5°, Verschiebung 5 %. **Ohne Farbton-Verschiebung**, damit Orange und Gelb
  unterscheidbar bleiben. Wirkt wie mehr Daten und macht das Modell robuster gegen leicht verschobene
  Kamera und anderes Licht.
- Evaluation: `./run_sort.sh --model outputs/<name>` (10 Läufe) →
  `results/sort_runs.csv` (pro Lauf: komplett ja/nein, Schritte, Fehlschläge, Eingriffe, Dauer),
  `results/sort_steps.csv` (pro Schritt: Teilaufgabe, Versuch, Erfolg) → Erfolgsquote pro Teilaufgabe.
- Zeilen mit `model = manuell` sind Probeläufe ohne Modell (Planer-Test), **nicht** als Modellergebnis werten.
- `--record` speichert jeden Modell-Versuch als Video-Datensatz (`datasets/eval/...`), gut für Folien-Videos.

## Robustheit & Stabilisierung im autonomen Lauf (für Folie 12)
| Option (`run_sort.sh`) | Wirkung |
|---|---|
| `--smooth 0.35` | Tiefpass (exponentieller gleitender Mittelwert) auf jeden Gelenk-Befehl gegen Zittern; Greifer schwächer geglättet, damit er schnell zugreift. 1 = aus |
| `--interp 2` | Zwischenschritte zwischen zwei Modell-Aktionen → weichere Bewegung |
| `--rtc` | Real-Time Chunking: weichere Übergänge zwischen Aktions-Blöcken (experimentell) |
| `--chunk 20` | Statt 50 nur N Aktionen ausführen, dann neu ins Bild schauen → reagiert auf verrutschte Klötze, greift genauer (etwas mehr Rechenlast) |
| `--retries 2` | Planer wiederholt fehlgeschlagene Teilaufgaben |
| (immer an) Greif-Kontrolle | `grip_check.py` erkennt über den Greiferwinkel, ob ein Klotz gegriffen oder leer zugegriffen wurde → `results/sort_grip.csv` |

**Greif-Kontrolle ohne Kamera** (`grip_check.py`, Folie „Robustheit“): Hält der Greifer einen Klotz, bleibt er
bei ~14–21 stehen, obwohl er weiter schliessen soll (Klotz blockiert); greift er leer, geht er bis ~0.
Die Schwellen stammen aus den eigenen Motor-Logs (`results/monitor/`). Rückspiel-Test auf diesen Logs:
41 von 52 Abschnitten mit gehaltenem Klotz erkannt; die übrigen liegen fast alle direkt am Anfang eines
Log-Abschnitts (Griff schon vor Beginn) bzw. in alten Daten vom 04.12. Nutzen: Fehler pro Schritt lassen sich
trennen in **Fehlgriff** (nichts gegriffen) und **Ablagefehler** (gegriffen, aber falsch abgelegt) → gute
Grundlage für die Fehleranalyse in der Evaluation. Am Roboter im autonomen Lauf noch nicht ausgewertet.
| `--dagger` | Korrektur-Daten sammeln (siehe Datenaufnahme) |

## Claude als Schiedsrichter (für Folie 13)
- `./run_sort.sh --model ... --judge`: Nach jedem Schritt bekommt Claude (`claude_judge.py`, Modell
  `claude-opus-5-5`) das Übersichtsbild (auf `workspace` zugeschnitten) und ggf. das Bild aus der Box
  und antwortet strukturiert: Erfolg ja/nein, Sicherheit, Begründung in einem Satz.
- Claude entscheidet; HSV ist Rückfallebene (ohne Internet/Zugang). Bei Uneinigkeit wird es angezeigt.
- Jede Prüfung steht in `results/judge.csv` (Aufgabe, HSV-Urteil, Claude-Urteil, Begründung, Bild)
  → für eine Folie auszählen: **Wie oft waren sich HSV und Claude einig, wo lag HSV daneben?**
- Zugang: `ant auth login` oder `ANTHROPIC_API_KEY`; der Key gehört nie ins Git (`.anthropic_key` ist ignoriert).
- Grenzen: 1–3 s pro Prüfung (für Erfolgskontrolle ok, nicht für die Steuerung), Orange/Gelb bei
  schlechtem Licht auch für Claude schwierig.

## Ausblick / weitere Verbesserungen (für Folie 16, nur Ideen, nicht umgesetzt)
- Mehr Demos pro Teilaufgabe (aktuell wenige pro Teilaufgabe) und gezielte DAgger-Korrekturen.
- ACT auf einer einzelnen Teilaufgabe als Vergleich zu SmolVLA (Aufgabenstellung nennt ACT).
- Greif-Kontrolle nutzen, um einen Fehlgriff sofort im Lauf abzubrechen und neu zu versuchen (bisher nur protokolliert).
- Aufbau mit Klebeband-Markierungen für Kamera, Blatt und Box fixieren; Belichtung/Weissabgleich der
  Kameras fest einstellen (dann aber für Aufnahme UND Test gleich).
- Checkpoints vergleichen (10k / 20k Schritte) statt nur den letzten zu testen.
- **Simulation mit NVIDIA Isaac** als zusätzliche Trainingsdaten: Mit LeIsaac (Isaac Lab + LeRobot) lässt
  sich ein simulierter SO-101 mit dem echten Leader-Arm steuern, Aufnahmen landen direkt im LeRobot-Format.
  So könnte eine Person echte und eine zweite virtuelle Demos parallel aufnehmen. Nicht umgesetzt, weil:
  Sim-Bilder sehen anders aus als die echten Kamerabilder (Licht, Kreide, Holz) → hilft nur bei sehr genau
  nachgebauter Szene, sonst kann das Modell schlechter werden; Aufbau (Szene, Kameras, Gelenkbereiche)
  dauert Tage; braucht eine RTX-GPU (konkurriert auf dem Schul-PC mit Aufnahme/Training) und einen
  zweiten Leader-Arm. Bei unserer Datenmenge bringen echte Demos / DAgger pro Stunde mehr;
  Bild-Augmentation deckt einen Teil des Effekts (Licht, Kameraversatz) bereits ab.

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
| `train.sh` | Training (SmolVLA / ACT / Diffusion), Bild-Augmentation |
| `rollout_smooth.py` | autonomer Lauf mit Glättung (`--smooth`), von `run_sort.sh` genutzt |
| `claude_judge.py` | Claude als Schiedsrichter (`--judge`) |
| `grip_check.py` | Greif-Kontrolle über den Greiferwinkel |
| `build_training_set.py` | Trainings-Datensatz aus allen Quellen (Modell-Erfolge, DAgger, Farbtausch, grp3, Tempo) |
| `clean_dataset.py` | Datensatz prüfen (Ausreisser) und bereinigen (weglassen, glätten) |
| `trim_episodes.py` | Episodenanfang abschneiden |
| `set_rest_pose.py`, `rest_pose.json` | feste Ruheposition |
| `live_view.py` | Kamera-Live-Fenster während der Aufnahme |
| `befehle.txt` | alle Befehle zum Kopieren |
