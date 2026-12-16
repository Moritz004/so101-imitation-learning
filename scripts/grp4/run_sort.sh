#!/usr/bin/env bash
# Sortier-Aufgabe autonom ausfuehren und auswerten.
#
#   ./run_sort.sh --manual --runs 1                     Planer + Kamera testen, ihr bewegt die Kloetze
#   ./run_sort.sh --model outputs/smolvla_sort         10 autonome Laeufe (Standard)
#   ./run_sort.sh --model outputs/smolvla_sort --runs 5 --condition anderes_licht
#   ./run_sort.sh --model outputs/smolvla_felder --order orange,yellow,green   andere Reihenfolge (Std. green,orange,yellow)
#
# Optionen: --runs N  --duration S (pro Teilaufgabe, Std. 20)  --retries N (Std. 2)  --condition NAME
# Ergebnisse: results/sort_runs.csv (pro Lauf), results/sort_steps.csv (pro Schritt), results/images/
set -euo pipefail
source "$(dirname "$0")/common.sh"
[[ "${1:-}" =~ ^(-h|--help)$ ]] && { sed -n '2,10p' "$0"; exit 0; }
if [[ " $* " == *" --manual "* ]]; then
    if [[ -f "$GRP4_DIR/look_pose.json" && " $* " != *" --no-wrist "* ]]; then
        check_devices follower top wrist          # Arm schaut von oben in die Box
        python "$GRP4_DIR/apply_calibration.py" follower || exit 1
    else
        check_devices top
    fi
else
    if [[ " $* " == *" --dagger "* ]]; then
        check_devices follower leader top wrist   # Korrektur-Modus braucht den Leader
        python "$GRP4_DIR/apply_calibration.py" || exit 1
    else
        check_devices follower top wrist
        python "$GRP4_DIR/apply_calibration.py" follower || exit 1
    fi
fi
args=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--model" ]]; then args+=(--model "$(realpath "$2")"); shift 2; else args+=("$1"); shift; fi
done
cd "$GRP4_DIR"
exec python sort.py run "${args[@]}"
