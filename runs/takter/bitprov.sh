#!/bin/bash
# Bitprovet: fyra körningar i referensträdet (REF) och i arbetsträdet, utskrifterna
# diffade utan tidtagning. bitprov.sh REF UTKATALOG
REF=$1; UT=$2; mkdir -p "$UT"; W=/home/joc/code/nep-process
kor() { # träd namn argument...
  local T=$1 N=$2; shift 2
  (cd "$T" && .venv/bin/python run_headless.py "$@" > "$UT/$N.txt" 2>&1)
}
for T in ref arb; do
  [ $T = ref ] && D=$REF || D=$W
  kor $D $T-o6 --scenario scenarios/oppen6.yaml --ticks 2160 --seed 1 --stats --report-every 720 --check-every 240 &
  kor $D $T-dygn --scenario $W/runs/timtick/oppen6-dygn.yaml --ticks 400 --seed 1 --stats --report-every 100 --check-every 100 &
  kor $D $T-256 --scenario scenarios/oppen6-256.yaml --ticks 720 --seed 2 --stats --report-every 240 --check-every 240 &
  kor $D $T-uf --scenario scenarios/oppen6-utan-fauna.yaml --ticks 400 --seed 1 --stats --report-every 100 --check-every 100 &
done
wait
F='ms/tick\|uppstart\|på [0-9.]*s\|rad population.py'
for N in o6 dygn 256 uf; do
  d=$(diff <(grep -v "$F" "$UT/ref-$N.txt") <(grep -v "$F" "$UT/arb-$N.txt") | wc -l)
  echo "$N: $(wc -l < "$UT/arb-$N.txt") rader, diff $d"
done
grep -h "SLUT" "$UT"/*.txt | head -8
