#!/usr/bin/env bash
# Harte Grenze fuer train_nacht.sh: zur Uhrzeit $STOPP ein noch laufendes Training beenden, danach PC ausschalten.
# Der letzte Checkpoint bleibt, fortsetzen mit train_nacht.sh. PC anlassen: touch results/nicht_ausschalten
#   NAME=smolvla_felder STOPP="2026-12-15 04:25" ./spaetestens_aus.sh
set -uo pipefail
cd "$(dirname "$0")"
: "${NAME:?}" "${STOPP:?}"; LOG=results/nacht_$NAME.log; PIDF=results/nacht_$NAME.pid
say() { echo "$(date '+%F %T') [Grenze] $*" | tee -a "$LOG"; }
ziel=$(date -d "$STOPP" +%s) || exit 1
say "harte Grenze $(date -d "@$ziel" '+%F %T')"
while (($(date +%s) < ziel)); do sleep 5; done
pid=$(cat "$PIDF" 2>/dev/null)
if [[ -n $pid ]] && ps -o args= -p "$pid" | grep -q "train_nacht\.sh"; then
    say "Zeit erreicht, Training wird gestoppt"
    kill -TERM "$pid"
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
fi
say "letzter Checkpoint: $(readlink "outputs/$NAME/checkpoints/last" || echo keiner)"
sync; sleep "${WARTEN:-60}"
if [[ -e results/nicht_ausschalten ]]; then say "PC bleibt an (results/nicht_ausschalten)"; exit 0; fi
for _ in 1 2 3; do say "schalte aus"; ${AUS_BEFEHL:-systemctl poweroff} && exit 0; sleep 20; done
say "AUSSCHALTEN FEHLGESCHLAGEN"; exit 1
