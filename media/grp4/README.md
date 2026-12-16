# Gruppe 4: Videos für die Präsentation

Alle Videos stammen von der Übersichtskamera und wurden während der autonomen Läufe automatisch aufgenommen
(`video_log.py`). Pro Video ein Versuch, also ein Klotz. Am Ende des Namens steht das Ergebnis:
`OK` = richtig abgelegt, `nicht` = nicht geschafft, `abbruch` = von uns abgebrochen.

## 2026-12-16: neuer Aufbau, Modell `smolvla_felder`

Neuer Aufbau ohne Box, mit festem Licht: Grün auf Grün, Gelb auf Gelb, Orange auf Pink.
SmolVLA, trainiert über Nacht mit 50'000 Schritten (Batch 32) auf 53 Aufnahmen.

| Ordner | Reihenfolge | Ergebnis |
|---|---|---|
| `lauf1_normal` | Grün, Orange, Gelb | komplett, Grün erst im 2. Versuch (Video des Fehlversuchs fehlt) |
| `lauf2_normal` | Grün, Orange, Gelb | komplett, alles im 1. Versuch |
| `lauf3_reihenfolge_orange_gelb_gruen` | Orange, Gelb, Grün | komplett, alles im 1. Versuch |
| `lauf4_reihenfolge_orange_gelb_gruen` | Orange, Gelb, Grün | komplett, alles im 1. Versuch |

12 von 13 Versuchen erfolgreich. Die Reihenfolge Orange, Gelb, Grün kam in den Trainingsdaten nie vor
(dort immer Grün, Orange, Gelb). Das Modell hat sie trotzdem geschafft.

## 2026-12-14: alter Aufbau, Fehlläufe

Früherer Aufbau mit Box und Kreidefeldern, Modell `smolvla_sort_v2`, Lauf vom 14.12. um 17:11.
Ausgewählte Fehlversuche zum Vergleich, z. B. Grün nicht auf das Feld gebracht, Grün nicht in die Box.
In zwei Videos rückt eine Hand den Klotz zurecht.

## Ergebnistabellen

In `scripts/grp4/results/`:

- `felder_runs.csv`: ein Lauf pro Zeile (Reihenfolge, komplett ja/nein, fehlgeschlagene Schritte, Dauer in s).
  Die Spalten `tower_built` und `tower_ok` stammen von der früheren Turm-Aufgabe und gelten hier nicht.
- `felder_steps.csv`: ein Versuch pro Zeile (Aufgabe, Versuch Nr., Erfolg 1/0).
- `felder_grip.csv`: Greifer-Messung pro Versuch. `grasped` misst den Widerstand beim Schliessen und erkennt
  nur den Würfel. Die flachen Deckel (Orange, Gelb) stehen dort auf 0, obwohl sie gegriffen und abgelegt
  wurden. Massgeblich für den Erfolg ist die Spalte `success`.
