#!/usr/bin/env bash
# Turm-Aufgabe autonom ausfuehren und auswerten.
#
#   ./run_tower.sh --manual --runs 1                     Planer + Kamera testen, ihr bewegt die Kloetze
#   ./run_tower.sh --model outputs/smolvla_tower         10 autonome Laeufe (Standard)
#   ./run_tower.sh --model outputs/smolvla_tower --runs 5 --condition anderes_licht
#
# Optionen: --runs N  --duration S (pro Teilaufgabe, Std. 20)  --retries N (Std. 2)  --condition NAME
# Ergebnisse: results/tower_runs.csv (pro Lauf), results/tower_steps.csv (pro Schritt), results/images/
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
    check_devices follower top wrist
    python "$GRP4_DIR/apply_calibration.py" follower || exit 1
fi
args=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--model" ]]; then args+=(--model "$(realpath "$2")"); shift 2; else args+=("$1"); shift; fi
done
cd "$GRP4_DIR"
exec python tower.py run "${args[@]}"
