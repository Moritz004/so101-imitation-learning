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
    local pat="bin/lerobot-(teleoperate|record|rollout)|grp4/(record_monitored|rollout_smooth)\\.py"
    if pgrep -f "$pat" >/dev/null; then
        warn "Laufende/haengende LeRobot-Prozesse werden beendet."
        pkill -INT -f "$pat" || true
        sleep 3
        pkill -KILL -f "$pat" || true
        sleep 1
    fi
    return 0
}

# Kamera-Ansicht: Rerun-Fenster stuerzt unter Wayland/NVIDIA ab und blockiert dann die Aufnahme.
# Deshalb laeuft Rerun als Server im Hintergrund, angezeigt wird im Browser.
VIEWER_PORT=9876
VIEWER_WEB_PORT=9090
export DISPLAY_ARGS="--display_ip=127.0.0.1 --display_port=$VIEWER_PORT"
start_viewer() {
    local url="http://localhost:$VIEWER_WEB_PORT/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A$VIEWER_PORT%2Fproxy"
    if ! (exec 3<>/dev/tcp/127.0.0.1/$VIEWER_PORT) 2>/dev/null; then
        setsid nohup rerun --serve-web --port "$VIEWER_PORT" --web-viewer-port "$VIEWER_WEB_PORT" \
            >/tmp/grp4_rerun.log 2>&1 </dev/null &
        for _ in $(seq 20); do (exec 3<>/dev/tcp/127.0.0.1/$VIEWER_PORT) 2>/dev/null && break; sleep 0.5; done
        xdg-open "$url" >/dev/null 2>&1 || true
    fi
    info "Kamera-Ansicht im Browser: $url"
}

# Eigenes Kamera-Live-Fenster fuer die Aufnahme (liest /tmp/grp4_live, siehe record_monitored.py)
start_live_view() {
    if ! pgrep -f "grp4/live_view.py" >/dev/null; then
        setsid nohup python "$GRP4_DIR/live_view.py" >/tmp/grp4_live_view.log 2>&1 </dev/null &
    fi
    info "Kamera-Fenster: 'grp4 Kameras (live)'"
}
