# Gemeinsame Konfiguration fuer alle grp4-Skripte (wird per `source` eingebunden).
# Hier anpassen statt in den einzelnen Skripten.

GRP4_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- Hardware ---------------------------------------------------------------
# Arme haengen am USB-Umschalter: muss auf IN1 stehen, sonst fehlen /dev/so101_*
export FOLLOWER_PORT="/dev/so101_follower"
export LEADER_PORT="/dev/so101_leader"
export FOLLOWER_ID="grp4_follower"      # eigene Kalibrierung (nicht die von grp3 ueberschreiben)
export LEADER_ID="grp4_leader"
# Kameras: /dev/top_camera = Uebersicht, /dev/wrist_camera = Greifer (Zuordnung ueber den USB-Port).
# Werden die Kamerakabel umgesteckt, sind die Namen vertauscht -> hier TOP_CAM/WRIST_CAM tauschen.
# Pruefen: python vision.py detect --save results/test.jpg  (muss die Uebersicht zeigen)
export TOP_CAM="/dev/top_camera"
export WRIST_CAM="/dev/wrist_camera"
export FPS=30
# Feste Belichtung (in 0.1 ms, max. 333 bei 30 fps) und fester Weissabgleich, gemessen 14.12. mit Lampe ueber dem Tisch.
# Nach der ersten Aufnahme NICHT mehr aendern. Gesetzt von kamera_fest.sh (laeuft bei jedem Start automatisch).
export TOP_EXPOSURE=80 TOP_WB=5500
export WRIST_EXPOSURE=65 WRIST_WB=5350

export CAMERAS="{ wrist: {type: opencv, index_or_path: $WRIST_CAM, width: 640, height: 480, fps: $FPS, fourcc: MJPG}, top: {type: opencv, index_or_path: $TOP_CAM, width: 640, height: 480, fps: $FPS, fourcc: MJPG}}"

# --- Daten / Training ---------------------------------------------------------
export DATASET_NAME="tower"
export DATASET_ROOT="$GRP4_DIR/datasets/$DATASET_NAME"
export DATASET_REPO_ID="local/grp4_$DATASET_NAME"
export OUTPUT_ROOT="$GRP4_DIR/outputs"

# SmolVLA-Basismodell kennt die Kameras als camera1..3 (Training UND Rollout brauchen diese Zuordnung)
export SMOLVLA_RENAME='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
