# grp4 – Turm bauen und abbauen mit dem SO-101

## Aufgabe
1. Der Arm findet mit der Übersichtskamera den **blauen Kasten** mit den Klötzen.
2. **Aufbau:** grün (Basis) → orange/gelb → gelb/orange  (schwarz wurde entfernt, weil die Kamera ihn nicht zuverlässig erkennt)
   - Orange/Gelb: Ist beim Start **gelb sichtbar und orange nicht**, kommt gelb zuerst, sonst orange.
   - Liegt der benötigte Klotz verdeckt im Kasten, werden die Klötze darüber zuerst herausgenommen
     und auf ihre Farbfläche gelegt. Später holt der Arm sie von dort für den Turm.
3. **Anschauen:** Der Turm bleibt 5 s stehen, die Kamera prüft die Reihenfolge.
4. **Abbau:** Immer den obersten Klotz auf seine Farbfläche des Blatts stellen.

## Wie es funktioniert
Die Aufgabe ist in **kurze Teilaufgaben** zerlegt, jede mit eigenem Task-Text:

| Teilaufgabe | Task-Text |
|---|---|
| Klotz auf den Turm | `Place the green block as the base of the tower`, `Put the <farbe> block on top of the tower` |
| Klotz auf Farbfläche | `Put the <farbe> block on the <farbe> square` |

- **Planer** (`tower.py`): Er entscheidet per HSV-Bilderkennung (`vision.py`), welche Teilaufgabe als
  Nächstes dran ist, und prüft nach jedem Schritt, ob er geklappt hat. Wenn nicht, wiederholt er den
  Schritt (bis zu 2-mal), danach bittet er euch, von Hand zu korrigieren.
- **Modell:** SmolVLA. Ein Modell für alle Teilaufgaben, gesteuert über den Task-Text.
  ACT versteht keinen Text und passt deshalb nicht zum Planer.

## Ablauf
```bash
cd ~/lerobot/grp4

# 0) Arme kalibrieren, Teleoperation üben   (USB-Umschalter auf IN1!)
./teleop.sh --calibrate          # einmalig
./teleop.sh

# 1) Bilderkennung einstellen (GUI)
python vision.py calibrate
#  a) Zonen ziehen: workspace (Tisch-Bereich, Hintergrund ausschliessen), tower (dort wird gebaut,
#     hoch genug für 3 Klötze). Die Übersichtskamera schaut NUR auf den Turm-Platz; Farbflächen werden
#     ignoriert (der Planer merkt sich, welche Klötze er dort abgelegt hat), die Box prüft die Greifer-Kamera.
#  b) Pro Farbe: Rechtsklick auf den Klotz → HSV-Bereich, mit Slidern nachjustieren.
#     Orange und gelb sauber trennen! Maske unten im Fenster kontrollieren.
#  c) Pro Klotz: einzeln und unverdeckt in den Kasten legen → "Referenzfläche = grösster Fleck"
#  d) Speichern → vision_config.json
python tower.py plan             # Test: Was erkennt der Planer, was würde er als Nächstes tun?
./run_tower.sh --manual --runs 1 # Planer komplett durchspielen, ihr bewegt die Klötze von Hand

# 1b) Box von oben anschauen (Greifer-Kamera) - einmalig einrichten
#     Arm vorher in die Ruheposition legen (zusammengeklappt, verdeckt nichts, stabil ohne Kraft)
python look.py pose              # Schau-Position: Arm von Hand über die Box führen, Live-Bild, speichern
python look.py calibrate         # Arm fährt hin, Farb-Kalibrierung der Greifer-Kamera (Anleitung im Fenster)
python look.py test              # Test: hinfahren, schauen, Ergebnis in results/look_test.jpg
#    Ab dann fährt der Arm vor jedem Planungsschritt kurz über die Box und prüft von oben,
#    welcher Klotz oben liegt. Abschalten mit --no-wrist.

# 2) Demos aufnehmen: Der Planer schlägt die nächste Teilaufgabe vor, ihr führt sie mit dem Leader aus
./record_tower.sh
#    Ziel: ~20–30 Demos pro Teilaufgabe. Kasten jedes Mal anders befüllen
#    (mal grün unten, mal gelb oben ...), damit auch das Wegräumen vorkommt.

# 3) Trainieren (SmolVLA, ~20k Schritte)
./train.sh

# 4) Autonom testen + auswerten (10 Läufe)
./run_tower.sh --model outputs/smolvla_tower
./run_tower.sh --model outputs/smolvla_tower --runs 5 --condition anderes_licht
```

Ergebnisse stehen in `results/tower_runs.csv` (pro Lauf: Turm gebaut / korrekt / komplett / Eingriffe),
in `results/tower_steps.csv` (Erfolgsquote pro Teilaufgabe) und als Bilder nach jedem Schritt in `results/images/`.

## Setup-Tipps
- **Hintergrund:** Die Übersichtskamera sieht den Raum (Fenster, Stühle, Personen). Die Zone
  `workspace` blendet ihn für die Erkennung aus, für das Modell bleibt er aber eine Störung.
  Am besten eine Wand oder Karton dahinter stellen.
- **Farbflächen:** nur farbige *Umrandungen*, keine gefüllten Flächen. Eine gefüllte Fläche sieht für die
  Kamera wie ein Klotz aus.
- Kasten, Blatt und Turm-Platz immer gleich hinstellen (Zonen sind fest; nur der Kasten wird gesucht).

## Dateien
| Datei | Zweck |
|---|---|
| `config.sh`, `common.sh` | Ports, Kameras (vertauscht, siehe Kommentar), Datensatzname |
| `vision.py` | HSV-Erkennung + Kalibrier-GUI → `vision_config.json` |
| `tower.py` | Planer, Aufnahme (`record`), autonomer Ablauf + Auswertung (`run`), Test (`plan`) |
| `teleop.sh` | Kalibrierung + Teleoperation |
| `record_tower.sh` | Aufnahme → `datasets/tower`, Zähler pro Teilaufgabe in `datasets/tower_tasks.csv` |
| `train.sh` | Training (SmolVLA / ACT / Diffusion) → `outputs/<name>` |
| `run_tower.sh` | Autonome Läufe → `results/` |
| `datasets/pick_place_*` | Kopie der grp3-Daten |
