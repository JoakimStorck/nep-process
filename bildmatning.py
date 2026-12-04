"""
bildmatning.py — vad bildrutan kostar i verklig skala (P9 A1, docs/bilden.md 18).

Mätningen rör inte simuleringen: den bygger en population ur ett scenario,
kör några tick och mäter sedan, utanför ticken,

  * uppstarten och minnet (största RSS);
  * tiden per tick utan viewer;
  * `frame_from_pop` (cellfälten, inga plantrader, som förvalet);
  * kopian av de cellfält en ögonblicksbild skulle ta (A4);
  * `pack` med och utan komprimering, och storleken;
  * hur mycket packning i en annan tråd bromsar ticken: samma antal tick
    utan tråd, med en tråd som packar oavbrutet (värsta fallet) och med en
    som packar två gånger i sekunden (A4:s tänkta takt);
  * rutorna (protokoll 11, A5): generationen ur en bildruta, hela världen på
    nivå 0 första gången och en vecka senare, och en förfrågan som en kamera
    i världens mitt skulle göra (nivå 0 nära, grövre längre bort).

    python bildmatning.py --scenario scenarios/arkiv/f6-1024-utan-fauna-jamvikt.yaml \\
        --seed 1 --varm 7 --matt 14

Talen skrivs som en rad `RESULTAT {...}` (json) sist, för krönikan.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import threading
import time

import numpy as np


def _rss_gb() -> float:
    # ru_maxrss är i kB på Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def _tick(pop, n: int) -> list[float]:
    ut = []
    for _ in range(n):
        t = time.perf_counter()
        pop.step()
        ut.append(time.perf_counter() - t)
    return ut


def _ogonblick(pop) -> dict[str, np.ndarray]:
    """Kopian A4 skulle göra i simuleringens tråd: cellfälten, inget mer."""
    w, st = pop.world, pop.store
    ut = {
        "detritus": np.array(w.detritus, copy=True),
        "flora_cell_mass": np.array(st.flora_cell_mass, copy=True),
        "flora_cell_claimed": np.array(st.flora_cell_claimed, copy=True),
        "water": np.array(w.water, copy=True),
        "soil_water": np.array(w.soil_water, copy=True),
    }
    if hasattr(w, "temperature_field"):
        ut["temperature"] = np.array(w.temperature_field(), copy=True)
    return ut


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--varm", type=int, default=7, help="tick före mätningen")
    # Floran går i veckotakt sedan 0288, så tiden per tick tas som medel över
    # hela veckor; en median skulle bara se de sex billiga tickarna.
    ap.add_argument("--matt", type=int, default=14, help="tick per jämförelse, helst delbart med 7")
    a = ap.parse_args()

    import run_headless as rh
    from viewframe import frame_from_pop, pack

    argv = sys.argv
    try:
        sys.argv = ["run_headless", "--scenario", a.scenario, "--seed",
                    str(a.seed), "--quiet"]
        ra = rh.parse_args()
    finally:
        sys.argv = argv
    rh.apply_scenario(ra)

    r: dict[str, object] = {"scenario": a.scenario, "seed": a.seed}
    t0 = time.perf_counter()
    pop = rh.build_population(ra, int(a.seed))
    r["uppstart_s"] = round(time.perf_counter() - t0, 1)
    r["celler"] = int(pop.grid.n_cells)
    r["plantor_start"] = int(np.count_nonzero(pop.store.alive[:pop.store.n]
                                               & (pop.store.kind[:pop.store.n] == 1)))
    r["rss_efter_uppstart_gb"] = round(_rss_gb(), 2)
    print(f"uppstart {r['uppstart_s']} s, {r['plantor_start']} plantor, "
          f"RSS {r['rss_efter_uppstart_gb']} GB", flush=True)

    _tick(pop, a.varm)
    bas = _tick(pop, a.matt)
    r["ms_per_tick"] = round(1000 * float(np.mean(bas)), 1)
    print(f"ms/tick (medel) {r['ms_per_tick']}", flush=True)

    # Bildrutan, tre gånger; medianen räknas.
    tf, tk, tp, tp0 = [], [], [], []
    for _ in range(3):
        t = time.perf_counter(); fr = frame_from_pop(pop); tf.append(time.perf_counter() - t)
        t = time.perf_counter(); _ogonblick(pop); tk.append(time.perf_counter() - t)
        t = time.perf_counter(); blob = pack(fr); tp.append(time.perf_counter() - t)
        t = time.perf_counter(); raw = pack(fr, compress=False); tp0.append(time.perf_counter() - t)
    med = lambda x: round(1000 * float(np.median(x)), 1)
    r.update(frame_from_pop_ms=med(tf), kopia_ms=med(tk), pack_ms=med(tp),
             pack_okomprimerad_ms=med(tp0), ruta_mb=round(len(blob) / 1e6, 2),
             ruta_okomprimerad_mb=round(len(raw) / 1e6, 2))
    print({k: r[k] for k in ("frame_from_pop_ms", "kopia_ms", "pack_ms",
                              "ruta_mb", "ruta_okomprimerad_mb")}, flush=True)

    # Packning i en annan tråd medan simuleringen tickar.
    def packa(stopp: threading.Event, paus: float, antal: list[int]) -> None:
        while not stopp.is_set():
            pack(fr)
            antal[0] += 1
            if paus:
                stopp.wait(paus)

    for namn, paus in (("oavbrutet", 0.0), ("2hz", 0.5)):
        stopp, antal = threading.Event(), [0]
        th = threading.Thread(target=packa, args=(stopp, paus, antal), daemon=True)
        th.start()
        t = time.perf_counter()
        med_trad = _tick(pop, a.matt)
        vagg = time.perf_counter() - t
        stopp.set(); th.join()
        r[f"ms_per_tick_packning_{namn}"] = round(1000 * float(np.mean(med_trad)), 1)
        r[f"packningar_per_s_{namn}"] = round(antal[0] / vagg, 2)
        print(f"packning {namn}: ms/tick {r[f'ms_per_tick_packning_{namn}']}, "
              f"{r[f'packningar_per_s_{namn}']} packningar/s", flush=True)

    # Utan tråd igen, så att en drift i ticken under mätningen syns.
    r["ms_per_tick_efter"] = round(1000 * float(np.mean(_tick(pop, a.matt))), 1)

    # Rutorna (A5). Generationen byggs i packartråden, blocken när en klient
    # ber om dem; ett block som inte ändrats packas inte om.
    from viewframe import TileGeneration, pack_tiles, tile_grid, tiles_from_rects

    W, H = int(pop.grid.width), int(pop.grid.height)
    ntx, nty = tile_grid(W, H)
    hel = tiles_from_rects(W, H, [[0, 0, ntx, nty, 0]])
    fr0 = frame_from_pop(pop)
    t = time.perf_counter(); g0 = TileGeneration(fr0); r["rutor_generation_kall_ms"] = round(1000 * (time.perf_counter() - t), 1)
    t = time.perf_counter(); m0, have = pack_tiles(g0, hel, {}); r["rutor_hela_niva0_ms"] = round(1000 * (time.perf_counter() - t), 1)
    r["rutor_hela_niva0_mb"] = round(len(m0) / 1e6, 2)
    _tick(pop, 7)
    fr1 = frame_from_pop(pop)
    t = time.perf_counter(); g1 = TileGeneration(fr1, g0); r["rutor_generation_ms"] = round(1000 * (time.perf_counter() - t), 1)
    r["rutor_nya_vecka"] = {g: int((g1.versions[g] > g0.versions[g]).sum()) for g in g1.versions}
    t = time.perf_counter(); m1, _ = pack_tiles(g1, hel, have); r["rutor_hela_vecka_ms"] = round(1000 * (time.perf_counter() - t), 1)
    r["rutor_hela_vecka_mb"] = round((len(m1) if m1 else 0) / 1e6, 2)
    # Kamera i mitten: nivå 0 i rutan och grannarna, nivå 2 ut till tre rutor,
    # nivå 4 resten. Kall, som när en klient ansluter.
    cx, cy = ntx // 2, nty // 2
    kam = tiles_from_rects(W, H, [[0, 0, ntx, nty, 4], [cx - 3, cy - 3, cx + 4, cy + 4, 2],
                                  [cx - 1, cy - 1, cx + 2, cy + 2, 0]])
    gk = TileGeneration(fr1)
    t = time.perf_counter(); mk, _ = pack_tiles(gk, kam, {})
    r["rutor_kamera_ms"] = round(1000 * (time.perf_counter() - t), 1)
    r["rutor_kamera_mb"] = round(len(mk) / 1e6, 3)
    print({k: v for k, v in r.items() if k.startswith("rutor")}, flush=True)
    r["rss_max_gb"] = round(_rss_gb(), 2)
    print("RESULTAT " + json.dumps(r, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
