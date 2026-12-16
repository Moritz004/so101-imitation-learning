#!/usr/bin/env bash
# Training unbeaufsichtigt laufen lassen: stuerzt es ab oder haengt es, geht es vom letzten Checkpoint weiter.
#   NAME=smolvla_felder STEPS=50000 SAVE=2500 ./train_nacht.sh      (Protokoll: results/nacht_<NAME>.log)
# AUS=1: nach erfolgreichem Ende (letzter Checkpoint geprueft) 5 min warten, dann PC ausschalten.
#        Abbrechen: touch results/nicht_ausschalten      Nach Fehlern wird NICHT ausgeschaltet.
# RESUME_EXTRA="--num_workers=6": Argumente nur fuers Fortsetzen. Wird der Speicher knapp (RAM+Swap frei < 7 GB),
#        wird direkt nach dem naechsten Checkpoint neu gestartet, unter 2.5 GB sofort.
# Weitere Argumente gehen an train.sh. Beenden: kill <PID aus results/nacht_<NAME>.pid>
set -uo pipefail
cd "$(dirname "$0")"
source ../.venv/bin/activate
: "${NAME:?}" "${STEPS:?}"; SAVE=${SAVE:-2500}; DATA=${DATA:-datasets/felder}; HANG=${HANG:-600}
OUT=outputs/$NAME; CK=$OUT/checkpoints; LOG=results/nacht_$NAME.log; RUN=results/nacht_${NAME}_ausgabe.log
mkdir -p results; echo $$ > "results/nacht_$NAME.pid"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
frei() { awk '/^MemAvailable/{a=$2}/^SwapFree/{b=$2}END{print int((a+b)/1024)}' /proc/meminfo; }
step() { [[ -e $CK/last ]] && echo $((10#$(basename "$(readlink -f "$CK/last")"))) || echo 0; }
PG=""
stop() { [[ -n $PG ]] && kill -TERM -- "-$PG" 2>/dev/null; sleep 5; [[ -n $PG ]] && kill -KILL -- "-$PG" 2>/dev/null; return 0; }
trap 'say "WAECHTER von aussen beendet"; stop; exit 1' TERM INT
fertig() {
    say "FERTIG $(step) Schritte"
    if ! python - "$CK/last/pretrained_model" <<'PY' >>"$RUN" 2>&1
import sys, torch
from safetensors.torch import load_file
t = load_file(sys.argv[1] + "/model.safetensors")
assert len(t) > 100 and all(torch.isfinite(v).all() for v in t.values() if v.is_floating_point())
PY
    then say "MODELL DEFEKT: letzter Checkpoint nicht lesbar oder enthaelt NaN - PC bleibt an"; exit 2; fi
    say "MODELL OK $(readlink -f "$CK/last")"
    [[ ${AUS:-0} == 1 ]] || exit 0
    sync; say "AUSSCHALTEN in 5 min"
    sleep "${AUS_WARTEN:-300}" & wait $!
    if [[ -e results/nicht_ausschalten ]]; then say "bleibt an (results/nicht_ausschalten)"; exit 0; fi
    say "schalte aus"; sync; ${AUS_BEFEHL:-systemctl poweroff} || say "AUSSCHALTEN FEHLGESCHLAGEN"
    exit 0
}
fehl=0
say "START Ziel $STEPS Schritte, Checkpoint alle $SAVE"
for versuch in $(seq 1 30); do
    vorher=$(step)
    if ((vorher >= STEPS)); then fertig; fi
    if ((vorher > 0)); then
        say "VERSUCH $versuch: weiter ab Schritt $vorher"
        setsid ./train.sh --resume --name "$NAME" ${RESUME_EXTRA:-} >>"$RUN" 2>&1 </dev/null &
    else
        [[ -d $OUT ]] && mv "$OUT" "${OUT}_abgebrochen_$(date +%H%M%S)"   # ohne Checkpoint nicht fortsetzbar
        say "VERSUCH $versuch: Beginn bei 0"
        setsid ./train.sh --dataset "$DATA" --name "$NAME" --steps "$STEPS" --save_freq="$SAVE" "$@" >>"$RUN" 2>&1 </dev/null &
    fi
    pid=$!; PG=$pid; t0=$(date +%s); gesehen=$vorher
    while kill -0 $pid 2>/dev/null; do
        sleep 10 & wait $!
        if (($(date +%s) - $(stat -c %Y "$RUN") > HANG)); then say "HAENGT seit $HANG s -> Neustart"; stop; fi
        f=$(frei); n=$(step)
        if ((f < 2500)); then say "SPEICHER fast voll ($f MB frei) -> Neustart"; stop
        elif ((n > gesehen)); then
            gesehen=$n
            if ((f < 7000 && n < STEPS)); then say "SPEICHER knapp ($f MB frei), Checkpoint $n da -> Neustart"; sleep 5; stop; fi
        fi
    done
    wait $pid; code=$?; stop; PG=""; jetzt=$(step)
    if ((jetzt >= STEPS)); then fertig; fi
    say "ABBRUCH Exit $code nach $(($(date +%s) - t0)) s, letzter Checkpoint $jetzt: $(tr '\r' '\n' <"$RUN" | grep -E 'Error|Killed' | tail -1 | cut -c1-200)"
    # zweimal ohne Fortschritt am selben Checkpoint -> einen frueheren nehmen
    if ((jetzt > vorher)); then fehl=0; else fehl=$((fehl + 1)); fi
    if ((fehl >= 2 && jetzt > 0)); then
        frueher=$(ls "$CK" | grep -E '^[0-9]+$' | sort -n | awk -v j=$jetzt '$1+0<j' | tail -1)
        [[ -n $frueher ]] && ln -sfn "$frueher" "$CK/last" && say "gehe zurueck auf Checkpoint $frueher" && fehl=0
    fi
    sleep 20 & wait $!
done
say "AUFGEGEBEN nach 30 Versuchen"; exit 1
