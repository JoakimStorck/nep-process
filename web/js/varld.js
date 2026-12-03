// varld.js — mottagarens bild av världen: cellfälten ur rutorna.
//
// Fälten hålls på nivå 0 för hela världen, som de heltal som kom på tråden;
// en grov nivå upprepas över sina celler, som i `viewframe.TileAssembler`.
// Varje ruta minns vilken nivå den senast fick, och vilka rutor som ändrats
// sedan ritningen sist hämtade dem (`takeDirty`), så att en textur bara laddas
// om där något nytt kommit.

import { dequant, tileGrid } from "./protokoll.js";

export class Varld {
  constructor(st) {
    this.width = st.scalars.grid_width;
    this.height = st.scalars.grid_height;
    this.nCells = this.width * this.height;
    this.hasTerrain = !!st.scalars.has_terrain;
    this.elevMin = st.scalars.elev_min;   // längdenheter (10 m)
    this.elevMax = st.scalars.elev_max;
    [this.ntx, this.nty] = tileGrid(this.width, this.height);
    // Den öppna regionen (protokoll 19, P10 steg 7): omlandet är ett fönster
    // om (W + 2m) × (H + 2m) celler kring regionen, statiskt, med höjden och
    // vattenytan i samma skala som `elevation01` och våtklassen.
    this.oppen = st.scalars.rand === "oppen";
    this.omlandM = this.oppen ? (st.scalars.omland_m || 0) : 0;
    this.omland = this.omlandM > 0 ? {
      hojd: st.arrays.omland_hojd01, yta: st.arrays.omland_yta01, vat: st.arrays.omland_vat,
    } : null;
    // Den sexhörniga regionen (protokoll 20, 0339): cellfälten kommer i den
    // omslutande rutan, och masken säger vilka platser som är regionens
    // celler. Tom för torusen och rektangeln, där varje plats är en cell.
    this.radie = st.scalars.radie || 0;
    const mk = st.arrays.region_mask;
    this.mask = mk && mk.length === this.nCells ? mk : null;
    this.fields = {};      // namn -> heltalsarray, nivå 0
    this.q = {};           // namn -> intervall eller null
    this.level = {};       // grupp -> Int8Array per ruta, −1 = ingen
    this.dirty = {};       // grupp -> Set av rutor
    this.groups = {};      // grupp -> fältnamn
    this.blocks = 0;
  }

  applyTiles(msg) {
    for (const b of msg.blocks) {
      if (b.g === "plantor") continue;   // mellanbandets plantor, inget cellfält
      if (!this.level[b.g]) {
        this.level[b.g] = new Int8Array(this.ntx * this.nty).fill(-1);
        this.dirty[b.g] = new Set();
        this.groups[b.g] = Object.keys(b.fields);
      }
      const f = 1 << b.L, W = this.width;
      for (const [name, { raw, q }] of Object.entries(b.fields)) {
        let dst = this.fields[name];
        if (!dst) {
          dst = new raw.constructor(this.nCells);
          this.fields[name] = dst;
          this.q[name] = q;
        }
        for (let r = 0; r < b.h; r++) {
          const src = Math.floor(r / f) * b.wl, row = (b.r0 + r) * W + b.c0;
          if (f === 1) {
            dst.set(raw.subarray(src, src + b.w), row);
          } else {
            for (let c = 0; c < b.w; c++) dst[row + c] = raw[src + Math.floor(c / f)];
          }
        }
      }
      this.level[b.g][b.tid] = b.L;
      this.dirty[b.g].add(b.tid);
      this.blocks++;
    }
  }

  // Rutorna i gruppen som ändrats sedan förra anropet.
  takeDirty(g) {
    const d = this.dirty[g];
    if (!d || d.size === 0) return [];
    const out = [...d];
    d.clear();
    return out;
  }

  // Ett fält som float32 i sina egna enheter (för HUD och prov).
  value(name) {
    const a = this.fields[name];
    return a ? dequant(a, this.q[name]) : null;
  }

  // Höjden i meter i en cell, ur 16-bitarsfältet och världens spann.
  heightM(cell) {
    const z = this.fields.elevation01;
    if (!z) return 0;
    return (this.elevMin + (z[cell] / 65535) * (this.elevMax - this.elevMin)) * 10;
  }
}
