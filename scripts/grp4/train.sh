#!/usr/bin/env bash
# Modell auf dem Turm-Datensatz trainieren.
#
#   ./train.sh                              SmolVLA, 20k Schritte -> outputs/smolvla_tower
#   ./train.sh --policy act                 ACT (versteht KEINEN Task-Text -> fuer den Planer ungeeignet,
#                                           nur als Vergleich / fuer einzelne Teilaufgaben)
#   ./train.sh --steps 30000 --name smolvla_tower_30k
#   ./train.sh --dataset datasets/pick_place_training --policy act --name act_grp3_50   (grp3-Daten)
#   ./train.sh --resume --name smolvla_tower     (abgebrochenes Training fortsetzen)
#   Weitere Argumente werden an lerobot-train durchgereicht (z. B. --batch_size=4 bei "CUDA out of memory").
#
# Hinweis: Bild-Augmentation ist absichtlich aus. Die Standard-Augmentation enthaelt Hue-Jitter,
# der Farben verschiebt - schlecht, weil orange/gelb unterschieden werden muessen.
set -euo pipefail
source "$(dirname "$0")/common.sh"

POLICY=smolvla; STEPS=""; NAME=""; RESUME=false; DATA="$DATASET_ROOT"; EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy) POLICY=$2; shift 2 ;;
        --steps) STEPS=$2; shift 2 ;;
        --name) NAME=$2; shift 2 ;;
        --dataset) DATA=$(realpath "$2"); shift 2 ;;
        --resume) RESUME=true; shift ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done
NAME=${NAME:-${POLICY}_$(basename "$DATA")}
OUT="$OUTPUT_ROOT/$NAME"

if $RESUME; then
    cfg="$OUT/checkpoints/last/pretrained_model/train_config.json"
    [[ -f "$cfg" ]] || { err "Kein Checkpoint zum Fortsetzen: $cfg"; exit 1; }
    exec lerobot-train --config_path="$cfg" --resume=true "${EXTRA[@]}"
fi

[[ -f "$DATA/meta/info.json" ]] || { err "Datensatz nicht gefunden: $DATA"; exit 1; }
[[ -e "$OUT" ]] && { err "$OUT existiert schon. Anderen --name waehlen oder --resume nutzen."; exit 1; }

case "$POLICY" in
    act)       POLICY_ARGS=(--policy.type=act); BATCH=8; STEPS=${STEPS:-30000} ;;
    diffusion) POLICY_ARGS=(--policy.type=diffusion); BATCH=8; STEPS=${STEPS:-50000} ;;
    smolvla)   # Basismodell erwartet camera1..3 -> unsere Kameras umbenennen, dritte bleibt leer
               POLICY_ARGS=(--policy.path=lerobot/smolvla_base --policy.empty_cameras=1
                            "--rename_map=$SMOLVLA_RENAME"); BATCH=8; STEPS=${STEPS:-20000} ;;
    *) err "Unbekannte Policy: $POLICY (act|diffusion|smolvla)"; exit 1 ;;
esac

mkdir -p "$OUTPUT_ROOT"
info "Training $POLICY auf $DATA ($(python -c "import json,sys;print(json.load(open(sys.argv[1]))['total_episodes'])" "$DATA/meta/info.json") Episoden), $STEPS Schritte -> $OUT"
lerobot-train \
    --dataset.repo_id="local/$(basename "$DATA")" --dataset.root="$DATA" \
    "${POLICY_ARGS[@]}" \
    --policy.device=cuda --policy.push_to_hub=false \
    --output_dir="$OUT" --job_name="$NAME" \
    --batch_size="$BATCH" --steps="$STEPS" --save_freq=10000 \
    --wandb.enable=false \
    "${EXTRA[@]}" 2>&1 | tee "$OUTPUT_ROOT/$NAME.log"
