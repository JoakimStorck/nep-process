"""
Följ florans utfall i en eller flera världsloggar medan körningarna går.

    python live_flora_plot.py runs/p500/*.world.jsonl
    python live_flora_plot.py runs/p500/*.world.jsonl --save flora.png   # en bild, utan fönster

Sex paneler, en färg per körning, tidsaxeln i år:

  stående massa      g/m² land, logaritmisk axel (startens topp är stor)
  produktion         g/m² och år; skuggans integral (0265) delad med den
                     verkliga tiden, glidande över `--glatta` månader
  strukturandel      heldragen, och rotandel streckad (populationsmedel)
  plantor            tusental, logaritmisk axel
  kvävet             totalt på land (heldragen) och fritt i marken (streckad), g/m²
  bindning           andel vattenbundna (heldragen) och ljusbundna (streckad),
                     glidande över samma fönster som produktionen

Ytan per landcell tas ur `--land-celler` (förval 52 429, alltså f6-256). Filerna
läses från början och sedan bara de rader som tillkommit, var `--poll` sekund.
Instrumentet läser bara loggarna.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import matplotlib

# Färger i fast ordning: körningen behåller sin färg oavsett hur många som visas.
FARGER = ["#2a6fdb", "#e0730d", "#1b9e5a", "#c23b7a", "#7a5cc4", "#8c6d1f", "#3aa6b9", "#b8402b"]

FALT = ("skugga_tid_man", "skugga_produktion_kg", "M_B", "flora_n", "flora_mean_structure",
        "flora_mean_root_alloc", "nutrient_free", "nutrient_in_flora", "nutrient_in_detritus",
        "flora_water_limited", "flora_light_limited")


class Logg:
    """En världslogg som läses stegvis."""

    def __init__(self, sokvag: str):
        self.sokvag = sokvag
        self.namn = os.path.basename(sokvag).replace(".world.jsonl", "").replace(".jsonl", "")
        self.pos = 0
        self.rest = ""
        self.d = {k: [] for k in FALT}

    def las(self) -> int:
        try:
            with open(self.sokvag, encoding="utf-8") as f:
                f.seek(self.pos)
                text = f.read()
                self.pos = f.tell()
        except FileNotFoundError:
            return 0
        text = self.rest + text
        rader = text.split("\n")
        self.rest = rader.pop()          # en ofullständig sista rad väntar till nästa gång
        n = 0
        for r in rader:
            if '"skugga_tid_man"' not in r:
                continue
            try:
                o = json.loads(r)
            except json.JSONDecodeError:
                continue
            for k in FALT:
                v = o.get(k)
                self.d[k].append(float(v) if v is not None else np.nan)
            n += 1
        return n

    def serier(self, land_m2: float, glatta_man: float) -> dict | None:
        tid = np.asarray(self.d["skugga_tid_man"])
        if tid.size < 2:
            return None
        t = np.cumsum(tid)
        a = lambda k: np.asarray(self.d[k])
        prod = a("skugga_produktion_kg")
        # Produktionen glidande över ett fönster i modelltid, delad med fönstrets tid.
        cp, ct = np.cumsum(prod), np.cumsum(tid)
        j = np.searchsorted(t, t - glatta_man)
        p_win = cp - np.where(j > 0, cp[np.maximum(j - 1, 0)], 0.0)
        t_win = ct - np.where(j > 0, ct[np.maximum(j - 1, 0)], 0.0)

        def glidande(v):
            # Tidsviktat medel över samma fönster: tar bort årstiden, som annars
            # ger svävningar när loggen samplas var tredje månad.
            cv = np.cumsum(np.nan_to_num(v) * tid)
            return (cv - np.where(j > 0, cv[np.maximum(j - 1, 0)], 0.0)) / np.maximum(t_win, 1e-9)
        return dict(
            ar=t / 12.0,
            massa=a("M_B") * 1000.0 / land_m2,
            prod=p_win / np.maximum(t_win, 1e-9) * 12.0 * 1000.0 / land_m2,
            struktur=a("flora_mean_structure"),
            rotandel=a("flora_mean_root_alloc"),
            plantor=a("flora_n") / 1000.0,
            kvave=(a("nutrient_free") + a("nutrient_in_flora") + a("nutrient_in_detritus")) * 1000.0 / land_m2,
            fri=a("nutrient_free") * 1000.0 / land_m2,
            vatten=glidande(a("flora_water_limited")),
            ljus=glidande(a("flora_light_limited")),
        )


PANELER = [
    ("Stående massa (log)", "g/m²", [("massa", "-")]),
    ("Produktion", "g/m² och år", [("prod", "-")]),
    ("Strukturandel (—) och rotandel (- -)", "andel", [("struktur", "-"), ("rotandel", "--")]),
    ("Plantor (log)", "tusental", [("plantor", "-")]),
    ("Kväve på land: totalt (—) och fritt (- -)", "g/m²", [("kvave", "-"), ("fri", "--")]),
    ("Bindning: vatten (—) och ljus (- -)", "andel av plantorna", [("vatten", "-"), ("ljus", "--")]),
]


def rita(fig, axlar, loggar, args):
    for ax in axlar:
        ax.clear()
    for i, lg in enumerate(loggar):
        s = lg.serier(args.land_celler * 100.0, args.glatta)
        if s is None:
            continue
        farg = FARGER[i % len(FARGER)]
        for ax, (titel, enhet, serier) in zip(axlar, PANELER):
            for nyckel, stil in serier:
                ax.plot(s["ar"], s[nyckel], stil, color=farg, lw=1.6,
                        label=lg.namn if stil == "-" else None)
    for ax, (titel, enhet, _) in zip(axlar, PANELER):
        if "(log)" in titel:
            ax.set_yscale("log")
        ax.set_title(titel, fontsize=10, loc="left")
        ax.set_ylabel(enhet, fontsize=9)
        ax.grid(True, color="#dddddd", lw=0.6)
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axlar[-2:]:
        ax.set_xlabel("modellår", fontsize=9)
    axlar[0].legend(fontsize=8, frameon=False, loc="best")
    sista = [lg.serier(args.land_celler * 100.0, args.glatta) for lg in loggar]
    langst = max((float(s["ar"][-1]) for s in sista if s is not None), default=0.0)
    fig.suptitle(f"Floran — {len(loggar)} körningar, längst {langst:.0f} år", fontsize=11)


def main() -> int:
    ap = argparse.ArgumentParser(description="Följ florans utfall i världsloggar.")
    ap.add_argument("filer", nargs="+", help="världsloggar (--world-log)")
    ap.add_argument("--poll", type=float, default=10.0, help="sekunder mellan läsningarna")
    ap.add_argument("--glatta", type=float, default=12.0,
                    help="produktionens glidande fönster i modellmånader")
    ap.add_argument("--land-celler", type=float, default=52429.0,
                    help="antal landceller (ytan är 100 m² per cell); förval f6-256")
    ap.add_argument("--save", type=str, default=None,
                    help="rita en gång och spara som bild i stället för att öppna fönster")
    args = ap.parse_args()

    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loggar = [Logg(f) for f in args.filer]
    for lg in loggar:
        lg.las()
    fig, ax = plt.subplots(3, 2, figsize=(13, 9), constrained_layout=True)
    axlar = list(ax.ravel())
    rita(fig, axlar, loggar, args)
    if args.save:
        fig.savefig(args.save, dpi=110)
        print(f"[live_flora_plot] {sum(len(l.d['M_B']) for l in loggar)} poster -> {args.save}")
        return 0
    plt.show(block=False)
    while plt.fignum_exists(fig.number):
        if sum(lg.las() for lg in loggar):
            rita(fig, axlar, loggar, args)
            fig.canvas.draw_idle()
        plt.pause(args.poll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
