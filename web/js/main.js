// main.js — sidan: anslutningen, världen och HUD:en.
//
// I A6 är sidan tom utom HUD:en och självtestet: den visar att varje array
// och varje rutblock avkodades till samma byte som servern packade (när
// servern körs med --serve-selftest), och samma tal som pygame-viewerns HUD.

import { Anslutning } from "./anslutning.js";
import { tileGrid } from "./protokoll.js";
import { Varld } from "./varld.js";

const WET_LAND = 0, WET_CHANNEL = 1, WET_LAKE = 2, WET_SEA = 3;

const state = {
  varld: null,
  frame: null,
  selftest: { ok: null, checked: 0, bad: [] },
  hud: [],
  status: "",
};
window.nep = state;

const hudEl = document.getElementById("hud");
const testEl = document.getElementById("selftest");

function noteSelftest(m) {
  state.selftest.checked += m.checked;
  if (m.bad.length) state.selftest.bad.push(...m.bad);
  if (state.selftest.checked > 0) state.selftest.ok = state.selftest.bad.length === 0;
}

let conn = null;
conn = new Anslutning({
  onStatus: (s) => { state.status = s; render(); },
  onStatic: (m) => {
    noteSelftest(m);
    state.varld = new Varld(m);
    const [ntx, nty] = tileGrid(state.varld.width, state.varld.height);
    // Självtestets sida vill ha hela världen i full upplösning, som pygame.
    conn.requestTiles([[0, 0, ntx, nty, 0]]);
  },
  onTiles: (m) => {
    noteSelftest(m);
    if (state.varld) state.varld.applyTiles(m);
  },
  onFrame: (m) => {
    noteSelftest(m);
    state.frame = m;
    render();
  },
});

const f = (x, n) => x.toFixed(n);
const pad = (s, n) => String(s).padStart(n);

// HUD:ens rader med samma tal och samma format som `WorldViewer._draw_hud`.
function hudLines() {
  const fr = state.frame, v = state.varld;
  if (!fr) return [];
  const s = fr.scalars;
  const fauna = fr.arrays.fauna_x ? fr.arrays.fauna_x.length : 0;
  const Tb = fr.arrays.T_band;
  const out = [];
  out.push(`t=${pad(f(s.t, 2), 8)}  tick=${s.tick}  pop=${pad(fauna, 4)}  born=${pad(s.births_total, 6)}  dead=${pad(s.deaths_total, 6)}`
    + (s.paused ? `  PAUS (${s.paused_by})` : ""));
  if (Tb && Tb.length) {
    let sum = 0, mn = Infinity, mx = -Infinity;
    for (const x of Tb) { sum += x; mn = Math.min(mn, x); mx = Math.max(mx, x); }
    out.push(`T(mean/min/max)=${pad(f(sum / Tb.length, 1), 5)}/${pad(f(mn, 1), 5)}/${pad(f(mx, 1), 5)}`);
  }
  let line = `flora_n=${pad(s.flora_n, 5)}  flora_mass=${f(s.flora_mass, 4)} kg`;
  const claimed = v && v.value("claimed");
  if (claimed) {
    let bare = 0, closed = 0;
    for (const c of claimed) { bare += Math.min(1, Math.max(0, 1 - c)); closed += c >= 1 ? 1 : 0; }
    line += `  mark: bar=${pad(f(100 * bare / claimed.length, 1), 4)}%  slutna celler=${pad(f(100 * closed / claimed.length, 1), 4)}%`;
  }
  out.push(line);
  if (v && v.hasTerrain && v.fields.wet_kind) {
    const wet = v.fields.wet_kind, soil = v.value("soil01");
    const n = Math.max(1, wet.length);
    let sea = 0, lake = 0, ch = 0;
    const land = [];
    for (let i = 0; i < wet.length; i++) {
      const k = wet[i];
      if (k === WET_SEA) sea++; else if (k === WET_LAKE) lake++; else if (k === WET_CHANNEL) ch++;
      if (k === WET_LAND && soil) land.push(soil[i]);
    }
    land.sort((a, b) => a - b);
    // numpy:s median: medel av de två mittersta vid jämnt antal.
    const m = land.length === 0 ? 0 : land.length % 2
      ? land[(land.length - 1) / 2] : 0.5 * (land[land.length / 2 - 1] + land[land.length / 2]);
    const sg = (x) => (x >= 0 ? "+" : "") + f(x, 2);
    out.push(`höjd ${sg(v.elevMin)}..${sg(v.elevMax)}  hav=${pad(f(100 * sea / n, 1), 4)}%  `
      + `sjö=${pad(f(100 * lake / n, 1), 4)}%  fåra=${pad(f(100 * ch / n, 2), 4)}%  markfukt=${f(m, 2)}`);
  }
  return out;
}

function render() {
  state.hud = hudLines();
  hudEl.textContent = [state.status, ...state.hud].join("\n");
  const st = state.selftest;
  if (!conn || !conn.selftest) {
    testEl.textContent = "självtest av (starta servern med --serve-selftest)";
    testEl.className = "";
  } else if (st.ok === null) {
    testEl.textContent = "självtest: väntar";
    testEl.className = "";
  } else if (st.ok) {
    testEl.textContent = `avkodning OK (${st.checked} arrayer och block)`;
    testEl.className = "ok";
  } else {
    testEl.textContent = `avkodningen skiljer: ${[...new Set(st.bad)].slice(0, 8).join(", ")}`;
    testEl.className = "fel";
  }
}
