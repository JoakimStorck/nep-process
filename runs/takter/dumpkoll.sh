#!/bin/bash
# Sluttillståndet bitvis och loggarna bytevis: referensträdet (REF) mot
# arbetsträdet. dumpkoll.sh REF UTKATALOG
REF=$1; D=$2; mkdir -p "$D"; W=/home/joc/code/nep-process; cd $W
for T in ref arb; do
  [ $T = ref ] && R=$REF || R=$W
  .venv/bin/python runs/takter/dump.py $R scenarios/oppen6-256.yaml 720 2 $D/$T-256.npz >/dev/null 2>&1 &
  .venv/bin/python runs/takter/dump.py $R scenarios/oppen6.yaml 2160 1 $D/$T-o6.npz >/dev/null 2>&1 &
  (cd $R && .venv/bin/python run_headless.py --scenario scenarios/oppen6-256.yaml --ticks 720 --seed 2 --stats --report-every 240 --pop-every 0.05 --pop-log $D/$T-pop256.jsonl --life-log $D/$T-life256.jsonl > /dev/null 2>&1) &
done
wait
.venv/bin/python -c "
import numpy as np
for t in ('256','o6'):
    a=np.load('$D/ref-'+t+'.npz'); b=np.load('$D/arb-'+t+'.npz')
    ks=sorted(set(a.files)|set(b.files)); bad=[k for k in ks if k not in a.files or k not in b.files or a[k].tobytes()!=b[k].tobytes()]
    print(t, len(ks), 'arrayer, olika:', bad[:10])"
cmp $D/ref-pop256.jsonl $D/arb-pop256.jsonl && cmp $D/ref-life256.jsonl $D/arb-life256.jsonl && echo "pop- och livsloggen lika ($(wc -l < $D/arb-pop256.jsonl) poster)"
