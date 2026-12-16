#!/usr/bin/env bash
# Demonstrationen fuer die Sortier-Aufgabe aufnehmen.
#
# Der Planer schaut vor jeder Aufnahme per Kamera auf die Szene und schlaegt die naechste
# Teilaufgabe vor (z. B. "Put the green block on the green square"). Ihr fuehrt sie mit dem
# Leader-Arm vor, jede Teilaufgabe ist eine kurze Episode (seit 14.12. ohne Box) -> datasets/felder.
# Mit einer Nummer koennt ihr gezielt eine Teilaufgabe waehlen, von der es noch wenige Demos gibt.
#
#   ./record_sort.sh                    1 Episode pro Aufnahme (dem Planer folgen)
#   MIT_BOX=1 ./record_sort.sh          alte Aufgabe mit Box -> old/datasets/sort
#   ./record_sort.sh --block 5          5x dieselbe Teilaufgabe (Szene in der Reset-Pause zuruecksetzen)
#   ./record_sort.sh --episode-time 25 --reset-time 10
#
# Tasten in lerobot-record:  Pfeil rechts = Episode fertig,  Pfeil links = neu aufnehmen,  Esc = Stopp
set -euo pipefail
source "$(dirname "$0")/common.sh"
[[ "${1:-}" =~ ^(-h|--help)$ ]] && { sed -n '2,15p' "$0"; exit 0; }
check_devices follower leader top wrist
python "$GRP4_DIR/apply_calibration.py" || exit 1
start_live_view
cd "$GRP4_DIR"
unset DATASET_ROOT DATASET_REPO_ID   # config.sh setzt "tower"; sort.py waehlt datasets/felder (MIT_BOX=1: old/datasets/sort)
exec python sort.py record "$@"
