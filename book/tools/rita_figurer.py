#!/usr/bin/env python3
"""Ritar bokens figurer ur figure-scripts/ till figures/<id>.pdf.

Ett skript heter `<id>-<namn>.py`, där id är figurens nummer i boken
(`14-10-et0-och-regn.py` → `figures/14-10.pdf`). En figur ritas om när pdf:en
saknas eller är äldre än sitt skript, stilen och hjälpmodulerna (de skript i
figure-scripts/ som inte bär ett figurnummer, som `stil.py` och
`varldar.py`) eller någon av modellens moduler i projektets rot, eftersom skripten läser modellens egna
funktioner. Figurerna är byggprodukter (`*.pdf` ignoreras av git); skripten
är källan.

    python3 tools/rita_figurer.py            # de inaktuella
    python3 tools/rita_figurer.py --alla     # alla
    python3 tools/rita_figurer.py 14-1 21-3  # de namngivna

Skripten körs med projektets virtuella miljö (`../.venv/bin/python`) om den
finns, annars med samma tolk som det här verktyget, och med lägsta
prioritet (nice 19), så att en pågående tidtagning inte störs.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

BOK = Path(__file__).resolve().parents[1]
ROT = BOK.parent
SKRIPT = BOK / "figure-scripts"
UT = BOK / "figures"
ID = re.compile(r"^(\d{2}-\d+|[A-Z]-\d+)-")


def tolk() -> str:
    venv = ROT / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


def main(argv: list[str]) -> int:
    alla = "--alla" in argv
    valda = {a for a in argv if not a.startswith("--")}
    hjalp = [p for p in SKRIPT.glob("*.py") if not ID.match(p.name)]
    beroenden = [*hjalp, *ROT.glob("*.py")]
    nyast_beroende = max(p.stat().st_mtime for p in beroenden if p.exists())
    fel = 0
    for skript in sorted(SKRIPT.glob("*.py")):
        m = ID.match(skript.name)
        if not m:
            continue
        fig_id = m.group(1)
        if valda and fig_id not in valda:
            continue
        pdf = UT / f"{fig_id}.pdf"
        if not (alla or valda) and pdf.exists():
            t = pdf.stat().st_mtime
            if t >= skript.stat().st_mtime and t >= nyast_beroende:
                continue
        r = subprocess.run(["nice", "-n", "19", tolk(), skript.name], cwd=SKRIPT,
                           capture_output=True, text=True,
                           env={**os.environ, "MPLBACKEND": "pdf"})
        if r.returncode != 0:
            fel += 1
            print(f"FEL i {skript.name}:\n{r.stderr}", file=sys.stderr)
        else:
            print(f"ritade {fig_id}")
    return 1 if fel else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
