#!/usr/bin/env bash
# Teleoperation (Leader -> Follower) mit beiden Kameras, zum Ueben und Testen des Setups.
#   ./teleop.sh              mit Kameras + Rerun-Anzeige
#   ./teleop.sh --calibrate  zuerst Follower und Leader kalibrieren (IDs aus config.sh)
set -euo pipefail
source "$(dirname "$0")/common.sh"

check_devices follower leader top wrist

if [[ "${1:-}" == "--calibrate" ]]; then
    shift
    python "$GRP4_DIR/calibrate_arm.py" follower
    python "$GRP4_DIR/calibrate_arm.py" leader
else
    python "$GRP4_DIR/apply_calibration.py" || exit 1
fi

start_viewer
exec lerobot-teleoperate \
    --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
    --robot.cameras="$CAMERAS" \
    --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID" \
    --fps="$FPS" --display_data=true $DISPLAY_ARGS "$@"
