#!/bin/bash
# Öppningsbilden till kapitel 13: planeten för frö 1 från rymden, med regionen
# som en gul ring, ur webbklientens rymdvy (planet.js, docs/bilden.md 19, 0526).
# Skriver figures/opening/13.png (byggprodukt, ignoreras av git).
#
# Startar en körning av oppen6 med bildservern på en egen port, öppnar sidan i
# Firefox utan fönster (webbprov.py), ställer kameran och klockan och sparar
# ritytan i 1 800 × 2 100 punkter. Kameran står 20 000 km över 10° N 16° Ö, och
# klockan vid regionen är 14.30, så att terminatorn går öster om kontinenten.
# Tar omkring en minut. Körs från book/:  tools/oppningsbild_13.sh
set -euo pipefail
BOK=$(cd "$(dirname "$0")/.." && pwd)
ROT=$(dirname "$BOK")
PY=${PY:-"$ROT/.venv/bin/python"}
[ -x "$PY" ] || PY=python3
PORT=${PORT:-8799}
LOGG=$(mktemp)
cd "$ROT"
"$PY" run_headless.py --scenario scenarios/oppen6.yaml --ticks 1000000 --seed 1 \
    --serve "$PORT" > "$LOGG" 2>&1 &
SIM=$!
trap 'kill $SIM 2>/dev/null || true; rm -f "$LOGG"' EXIT
for _ in $(seq 1 180); do grep -q lyssnar "$LOGG" && break; sleep 1; done
grep -q lyssnar "$LOGG" || { echo "servern startade inte:"; cat "$LOGG"; exit 1; }
mkdir -p "$BOK/figures/opening"
"$PY" webbprov.py --url "http://127.0.0.1:$PORT/" \
    --vanta "window.nep && window.nep.varld && window.nep.frame" \
    --js "window.nep.tillPlaneten(false)" --js "vila:8000" \
    --js "window.nep.renderer.setSize(1800, 2100, false); window.nep.klocka = 14.5; const p = window.nep.planet; p.ringPx = 14; p.lat = 10 * Math.PI / 180; p.lon = 16 * Math.PI / 180; p.h = 20000" \
    --efter-ms 6000 --kanvas "$BOK/figures/opening/13.png" | grep -v '^konsol' || true
