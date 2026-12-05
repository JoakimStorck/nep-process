// markorer.js — var djuren är (docs/bilden.md 14, instrument).
//
// Ett djur på 0,3–0,5 m är en bildpunkt vid några hundra meter och skyms av
// plantorna nära. Markörerna visar var vart och ett står: en tunn lodrät
// linje från ryggen och uppåt, med djurets id och våta massa överst. Platsen
// är den ritade kroppens (djur.js, samma uppspelningsklocka och samma kopia
// av torusen), så att markören följer djuret.
//
// Konventioner: linjen är 36 bildpunkter lång oavsett avstånd, och en
// etikett som skulle täcka en närmare utelämnas (linjen ritas ändå). Av och
// på med M.
//
// Terrängen skymmer markören (0414). Den del av linjen som ligger bakom en
// höjd ritas inte: står djuret bakom en kulle syns bara linjens övre del, och
// etiketten syns om linjens topp gör det. Siktlinjen från kameran provas över
// markens höjd (`ground`) en gång per cellbredd, högst 128 prov, och ger den
// lägsta höjd vid djuret som syns över all terräng däremellan. Plantorna
// skymmer inte markören.

import * as THREE from "three";
import { CELL_DX } from "./geometri.js";

const LINJE_PX = 36;
const MAX_PROV = 128;     // siktlinjens prov per markör, högst
const TEXT = "11px Menlo, 'DejaVu Sans Mono', monospace";
const RUTA = 64;          // px, rutnätet för etiketternas krockprov

export class Markorer {
  constructor(canvas, kamera, djur) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.kamera = kamera;
    this.djur = djur;
    this.pa = false;
    this.antal = 0;           // ritade markörer, för prov
    this.etiketter = 0;       // ritade etiketter, för prov
    this._p = new THREE.Vector3();
    this._tomt = true;
  }

  vaxla() { this.pa = !this.pa; }

  // Den lägsta höjd vid (x, z) som syns från kameran över terrängen mellan
  // dem, i meter: siktlinjen till (x, y, z) går över marken g vid andelen f
  // av vägen om kp.y + f·(y − kp.y) > g, alltså om y > kp.y + (g − kp.y)/f.
  // Provet vid djuret självt räknas inte.
  synligFran(x, z) {
    const kp = this.kamera.pos, ground = this.djur.ground;
    const dx = x - kp.x, dz = z - kp.z, D = Math.hypot(dx, dz);
    const n = Math.min(MAX_PROV, Math.ceil(D / CELL_DX));
    let y = -Infinity;
    for (let i = 1; i < n; i++) {
      const f = i / n;
      const yk = kp.y + (ground(kp.x + f * dx, kp.z + f * dz) - kp.y) / f;
      if (yk > y) y = yk;
    }
    return y;
  }

  rita() {
    const c = this.canvas, ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    const W = Math.round(c.clientWidth * dpr), H = Math.round(c.clientHeight * dpr);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; this._tomt = true; }
    if (!this.pa || !this.djur.lage) {
      if (!this._tomt) { ctx.clearRect(0, 0, W, H); this._tomt = true; }
      this.antal = this.etiketter = 0;
      return;
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.scale(dpr, dpr);
    this._tomt = false;
    const w = c.clientWidth, h = c.clientHeight;
    const cam = this.kamera.cam, kp = this.kamera.pos, p = this._p, ground = this.djur.ground;

    // Skärmpunkterna, närmast först.
    const pt = [];
    for (const [id, L] of this.djur.lage) {
      const kr = L.t.k;
      const y = ground(L.x, L.z) + kr.h + kr.H;
      p.set(L.x, y, L.z).project(cam);
      if (p.z > 1 || p.z < -1) continue;
      const sx = (p.x + 1) * 0.5 * w, sy = (1 - p.y) * 0.5 * h;
      if (sx < -50 || sx > w + 50 || sy < 0 || sy > h + LINJE_PX + 20) continue;
      // Linjen börjar där den syns över terrängen.
      let s0 = sy;
      const ys = this.synligFran(L.x, L.z);
      if (ys > y) {
        p.set(L.x, ys, L.z).project(cam);
        s0 = p.z > 1 ? -Infinity : (1 - p.y) * 0.5 * h;
        if (s0 <= sy - LINJE_PX) continue;      // helt skymd
      }
      pt.push({ id, sx, sy, s0, M: kr.M, d: Math.hypot(L.x - kp.x, y - kp.y, L.z - kp.z) });
    }
    pt.sort((a, b) => a.d - b.d);

    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const q of pt) { ctx.moveTo(q.sx + 0.5, q.s0); ctx.lineTo(q.sx + 0.5, q.sy - LINJE_PX); }
    ctx.strokeStyle = "rgba(0,0,0,0.55)";
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.strokeStyle = "#f0e0a0";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.font = TEXT;
    ctx.textBaseline = "bottom";
    ctx.textAlign = "center";
    ctx.lineJoin = "round";
    const upptagen = new Map();   // ruta -> [rektanglar]
    const krock = (r) => {
      for (let i = Math.floor(r[0] / RUTA); i <= Math.floor(r[2] / RUTA); i++)
        for (let j = Math.floor(r[1] / RUTA); j <= Math.floor(r[3] / RUTA); j++)
          for (const s of upptagen.get(i * 100003 + j) || [])
            if (r[0] < s[2] && s[0] < r[2] && r[1] < s[3] && s[1] < r[3]) return true;
      return false;
    };
    const lagg = (r) => {
      for (let i = Math.floor(r[0] / RUTA); i <= Math.floor(r[2] / RUTA); i++)
        for (let j = Math.floor(r[1] / RUTA); j <= Math.floor(r[3] / RUTA); j++) {
          const k = i * 100003 + j;
          if (!upptagen.has(k)) upptagen.set(k, []);
          upptagen.get(k).push(r);
        }
    };
    let e = 0;
    for (const q of pt) {
      const text = `${q.id} · ${q.M.toFixed(q.M < 10 ? 2 : 1).replace(".", ",")} kg`;
      const tw = ctx.measureText(text).width, ty = q.sy - LINJE_PX - 2;
      const r = [q.sx - tw / 2 - 2, ty - 13, q.sx + tw / 2 + 2, ty + 1];
      if (krock(r)) continue;
      lagg(r);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(0,0,0,0.7)";
      ctx.strokeText(text, q.sx, ty);
      ctx.fillStyle = "#f0e0a0";
      ctx.fillText(text, q.sx, ty);
      e++;
    }
    this.antal = pt.length;
    this.etiketter = e;
  }
}
