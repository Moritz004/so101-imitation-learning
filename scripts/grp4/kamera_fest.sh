#!/usr/bin/env bash
# Belichtung und Weissabgleich beider Kameras fest einstellen (Werte: config.sh).
# Noetig nach PC-Neustart oder Umstecken, bevor ihr vision.py oder sort.py plan direkt aufruft.
# record_sort.sh und run_sort.sh machen das selbst.
set -euo pipefail
source "$(dirname "$0")/common.sh"
fix_camera_light
