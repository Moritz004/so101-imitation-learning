# Hilfsfunktionen fuer die grp4-Skripte (per `source` eingebunden).
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

err()  { echo -e "\e[31m[FEHLER]\e[0m $*" >&2; }
ok()   { echo -e "\e[32m[OK]\e[0m $*"; }
warn() { echo -e "\e[33m[WARNUNG]\e[0m $*"; }
info() { echo -e "\e[36m==>\e[0m $*"; }

# venv aktivieren, falls noch nicht geschehen
if ! command -v lerobot-record >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$GRP4_DIR/../.venv/bin/activate" || { err "venv nicht gefunden"; exit 1; }
fi

check_devices() {  # Aufruf: check_devices follower leader top wrist
    local missing=false dev
    for what in "$@"; do
        case "$what" in
            follower) dev=$FOLLOWER_PORT ;; leader) dev=$LEADER_PORT ;;
            top) dev=$TOP_CAM ;;           wrist) dev=$WRIST_CAM ;;
        esac
        if [[ -e "$dev" ]]; then ok "$what: $dev"; else err "$what fehlt: $dev"; missing=true; fi
    done
    if $missing; then
        warn "Arme fehlen? USB-Umschalter auf IN1 stellen."
        exit 1
    fi
    # Haengende LeRobot-Prozesse blockieren Ports und Kameras
    if pgrep -f "bin/lerobot-(teleoperate|record|rollout)" >/dev/null; then
        warn "Laufende LeRobot-Prozesse werden beendet."
        pkill -f "bin/lerobot-(teleoperate|record|rollout)" || true
        sleep 1
    fi
    return 0
}
