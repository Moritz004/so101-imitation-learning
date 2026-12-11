# Laborübung: Imitation Learning

Dank moderner KI-Modelle können Roboter heutzutage anhand von Demonstrationen lernen, Aufgaben autonom auszuführen. In dieser Arbeitsstation werdet ihr die **LeRobot-Plattform von HuggingFace** kennenlernen und mit dem 6-Achs-Roboter **SO-101** eine einfache Pick-and-Place-Aufgabe lösen.

---

### Aufgabe 1: Arbeitsraum definieren und gestalten
Definiert eine konkrete, einfache Pick-and-Place-Aufgabe (z. B. einen Würfel aus Zone A in einen Behälter befördern) und gestaltet dazu einen geeigneten Arbeitsraum. 

* Platziert den **Follower-Roboterarm** und die **Kameras** so, dass die Aufgabe ausschliesslich über die Kamera-Streams gelöst werden kann – ohne direkt auf den Roboter schauen zu müssen.
* Achtet darauf, dass keine Kabel, Schatten oder störende Hintergründe im Sichtfeld der Kameras vorhanden sind.
* **Meilenstein:** Diskutiert euer finale Setup mit dem Dozenten, bevor ihr fortfahrt.

---

### Aufgabe 2: Kalibrierung & Teleoperation
Kalibriert mithilfe des LeRobot-Frameworks den **Leader-** und den **Follower-Roboterarm** (siehe [LeRobot Dokumentation](https://huggingface.co/docs/lerobot/main/en/installation) und [diese Hinweise](lerobot/DefinePorts.md)).

* Achtet darauf, dass keine Kabel den Bewegungsraum der Motoren einschränken.
* Testet mithilfe der Teleoperation (`teleoperate`), ob ihr die Pick-and-Place-Aufgabe mit der Bedienung des Leader-Arms rein visuell über die Monitor-Streams zuverlässig lösen könnt.

---

### Aufgabe 3: Daten sammeln
Zeichnet ca. **50 qualitativ hochwertige Trajektorien** (Demonstrationen) auf. 

* Es erfordert etwas Erfahrung und Training, den Roboter flüssig zu bedienen.
* **Wichtig:** Schaut während der Aufzeichnung ausschliesslich auf die Videostreams der Kameras – der Follower-Arm darf sich nicht im direkten Blickfeld befinden.

---

### Aufgabe 4: Training & Evaluation
Trainiert ein geeignetes KI-Modell (z. B. *ACT* oder *Diffusion Policy* aus der LeRobot-Bibliothek), um die Aufgabe autonom zu lösen.

1. **Modellauswahl:** Welches Modell bietet sich an und warum? (Bedenkt Trainingsdauer, Datenmenge und Modellarchitektur).
2. **Bewertung:** Wie gut kann das trainierte Modell die Aufgabe ausführen? Führt ca. 10 autonome Testläufe durch und ermittelt die Erfolgsquote.