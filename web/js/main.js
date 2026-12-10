// main.js — sidan: anslutningen, världen, scenen, kameran och HUD:en.
//
// Självtestet står kvar uppe till höger: med --serve-selftest visar det att
// varje array och rutblock avkodades till samma byte som servern packade.
// HUD:en har pygame-viewerns rader (prövat lika i 0304), kamerans läge och
// de konventioner som just nu ritas (docs/bilden.md 15): det som är
// konvention ska gå att se på skärmen.

import * as THREE from "three";
import { Anslutning } from "./anslutning.js";
import { taBild } from "./bild.js";
import { Atmosfar, SIKT_KM } from "./atmosfar.js";
import { Djur } from "./djur.js";
import { Flora, MELLAN_M, NARA_M } from "./flora.js";
import { CELL_DX, CELL_DZ, extentM } from "./geometri.js";
import { Kamera } from "./kamera.js";
import { Markorer } from "./markorer.js";
import { Planet } from "./planet.js";
import { koschmieder } from "./prov.js";
import { tileGrid } from "./protokoll.js";
import { solen } from "./sol.js";
import { Terrang } from "./terrang.js";
import { Vatten } from "./vatten.js";
import { Varld } from "./varld.js";

const WET_LAND = 0, WET_CHANNEL = 1, WET_LAKE = 2, WET_SEA = 3;

const state = {
  varld: null,
  frame: null,
  selftest: { ok: null, checked: 0, bad: [] },
  hud: [],
  status: "",
  konventioner: new Map(),   // namn -> kort text, visas i HUD:en
  ritade: 0,                 // antal ritade bilder, för prov
  klocka: 10.0,              // soltid; konvention, modellens minsta steg är dygnet
  terrang: null,
  vatten: null,
  sol: null,
};
window.nep = state;

const hudEl = document.getElementById("hud");
const testEl = document.getElementById("selftest");
const konvEl = document.getElementById("konv");

// --- scenen ---
const canvas = document.getElementById("vy");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
renderer.setSize(window.innerWidth, window.innerHeight, false);
// Ljuset räknas i fysiska enheter och mappas till skärmen av ACES-typ
// (docs/bilden.md 12); exponeringen sätts i skuggarna (atmosfar.js).
renderer.toneMapping = THREE.ACESFilmicToneMapping;
const scene = new THREE.Scene();
const atm = new Atmosfar(renderer, scene);
state.atm = atm;
// Proven i sidan, för webbprov.py.
state.prov = { koschmieder: (d) => koschmieder(state, d) };
state.konventioner.set("himmel", `klar himmel (molnen modelleras inte), sikt ${SIKT_KM} km, automatisk exponering`);
const kamera = new Kamera(canvas, window.innerWidth / window.innerHeight);
const djur = new Djur(scene, atm, kamera);
state.djur = djur;
// Markörerna över djuren (M), ovanpå bilden.
const markorer = new Markorer(document.getElementById("markor"), kamera, djur);
state.markorer = markorer;
// Kameran i ett djurs ögon (0415): klicket väljer djuret vars markör eller
// kropp ligger vid siktet (musen låst) eller under pekaren; V tillbaka.
kamera.oga = () => (djur.foljd !== null ? djur.oga : null);
kamera.klick = (e) => {
  const last = document.pointerLockElement === canvas;
  const r = canvas.getBoundingClientRect();
  const id = last ? markorer.valj(r.width / 2, r.height / 2)
                  : markorer.valj(e.clientX - r.left, e.clientY - r.top);
  if (id === null) return false;
  foljDjur(id);
  return last;
};
function foljDjur(id) {
  djur.foljd = id;
  kamera.folj(id);
  state.konventioner.set("djurets ögon", `kameran i djur ${id}s ögon: huvudets mitt en fjärdedel av huvudet fram och en tredjedel upp, blicken längs kursen strax under horisonten, musen vrider inom ±150° och ±60°, bildvinkel 90°; djurets hals och huvud ritas inte (V: tillbaka)`);
}
function slappDjur() {
  djur.foljd = null;
  djur.oga = null;
  kamera.slapp();
  state.konventioner.delete("djurets ögon");
}
// Planeten från rymden (0526): P, eller kameran över AUTO_KM. Markkamerans läge
// sparas och tas tillbaka när vyn stängs, under gränsen.
const AUTO_KM = 30;
const planet = new Planet(canvas, atm);
state.planet = planet;
const markorEl = document.getElementById("markor");
function tillPlaneten(auto) {
  if (kamera.foljer) slappDjur();
  const k = kamera.state, v = state.varld;
  state.markkamera = k;
  kamera.vilande = true;
  kamera.keys.clear();
  if (document.pointerLockElement) document.exitPointerLock();
  markorEl.style.display = "none";
  // Kursen räknas från norr (−z) mot öster (+x); lutningen från lodlinjen.
  planet.oppna(auto ? { h: k.y / 1000, kurs: -k.yaw, luta: Math.PI / 2 + k.pitch }
                    : { h: 8000, kurs: 0, luta: 0 });
  planet.ladda().then(() => {
    // Punkten under kameran: regionens position och kamerans förskjutning
    // från regionens mitt (norr = −z), på klotet.
    const rg = planet.data.huvud.region, R = planet.data.huvud.radie_km * 1000;
    const [wM, hM] = v ? extentM(v.width, v.height) : [0, 0];
    const lat = rg.latitud * Math.PI / 180 - (k.z - hM / 2) / R;
    planet.lat = lat;
    planet.lon = rg.longitud * Math.PI / 180 + (k.x - wM / 2) / (R * Math.max(Math.cos(lat), 0.05));
  }).catch(() => {});
}
function franPlaneten() {
  planet.stang();
  kamera.vilande = false;
  markorEl.style.display = "";
  const k = state.markkamera;
  if (k) kamera.set({ ...k, y: Math.min(k.y, 0.8 * AUTO_KM * 1000) });
  state.konventioner.delete("planeten");
}
// Skärmbilden (0554): B sparar vyn hos servern, med vyns läge som metadata.
let bildPagar = false;
async function sparaBild() {
  if (bildPagar) return;
  bildPagar = true;
  const fr = state.frame, k = kamera.state;
  const medMarkorer = markorer.pa && !planet.aktiv;
  const vyLage = {
    sim: fr ? { t: fr.scalars.t, tick: fr.scalars.tick } : {},
    vy: planet.aktiv ? "planeten" : "landskapet",
    kamera: planet.aktiv
      ? { lat_grader: planet.lat * 180 / Math.PI, lon_grader: planet.lon * 180 / Math.PI,
          konvention: planet.konvention() }
      : { x: k.x, y: k.y, z: k.z, yaw: k.yaw, pitch: k.pitch, flyger: k.fly,
          foljer_djur: kamera.foljer ? kamera.foljer.id : null },
    sol_klockan: state.klocka,
    markorer: medMarkorer,
    hud: hudEl.textContent.split("\n"),
    konventioner: Object.fromEntries(state.konventioner),
  };
  const fore = state.status;
  try {
    const fil = await taBild({ vy: canvas, markor: medMarkorer ? markorEl : null, vyLage });
    state.status = `bild sparad: ${fil}`;
  } catch (err) {
    state.status = `bilden sparades inte: ${err.message}`;
  } finally {
    bildPagar = false;
    setTimeout(() => { if (state.status.startsWith("bild")) state.status = fore; }, 6000);
  }
}
state.sparaBild = sparaBild;

function textensSynlighet() {
  for (const el of [hudEl, konvEl, testEl]) el.style.display = state.utanText ? "none" : "";
}
state.textensSynlighet = textensSynlighet;
state.tillPlaneten = tillPlaneten;
state.franPlaneten = franPlaneten;
state.foljDjur = foljDjur;
state.slappDjur = slappDjur;
state.konventioner.set("djur", "djuren efter förlagan (docs/djurens-anatomi.md 4): kroppen ur ram, mager massa, reserv och foster; trav efter sträckan; huvudet nere vid födosök; skugga i plantornas skuggkarta (50 m kring kameran); ritade en och en halv bildruta bakåt i modellens tid");
const flora = new Flora(scene, atm, kamera);
state.flora = flora;
djur.kastaSkugga(flora.skuggScen);
state.konventioner.set("flora", `varje planta till ${MELLAN_M / 1000} km som sina skott i modellens storlek (höjd, antal, bladyta, stjälkens diameter): blad omväxlande i två rader eller i spiral efter styvheten, längd/bredd 20 till 2,5, böjda nedåt; upp till 1 024 skott per planta inom 6 m, 256 till 25 m, 64 till 90 m, 16 bortom och 4 i mellanbandet, bladen breddade när färre ritas och resten av täckningen i markens ton; färg ur bladandel, struktur och ton (platsen i cellen är modellens)`);
state.kamera = kamera;
state.scene = scene;
state.renderer = renderer;
// Grafikkortet sidan ritar på, som webbläsaren uppger det (Firefox ger ett
// grovt namn, "…, or similar"; docs/bilden.md 9.13).
state.grafik = (() => {
  const gl = renderer.getContext(), e = gl.getExtension("WEBGL_debug_renderer_info");
  return e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
})();
// Bildtiden och loopens JavaScript-tid i ms, glidande medel över ~20 bilder.
state.bildtid = { ms: 0, js: 0 };

// Ett rutnät på havsnivån tills terrängen finns, så att rörelsen syns.
// Konvention: en linje per kilometer.
let rutnat = null;
function byggRutnat(wM, hM) {
  if (state.terrang) return;
  if (rutnat) scene.remove(rutnat);
  const size = Math.max(wM, hM);
  rutnat = new THREE.GridHelper(size, Math.round(size / 1000), 0x335577, 0x557799);
  rutnat.position.set(size / 2, 0, size / 2);
  scene.add(rutnat);
  state.konventioner.set("rutnät", "rutnät 1 km på havsnivån (ingen terräng ännu)");
}

window.addEventListener("resize", () => {
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  kamera.cam.aspect = window.innerWidth / window.innerHeight;
  kamera.cam.updateProjectionMatrix();
});

function noteSelftest(m) {
  state.selftest.checked += m.checked;
  if (m.bad.length) state.selftest.bad.push(...m.bad);
  if (state.selftest.checked > 0) state.selftest.ok = state.selftest.bad.length === 0;
}

let conn = null;
conn = new Anslutning({
  onStatus: (s) => { state.status = s; },
  onStatic: (m) => {
    noteSelftest(m);
    const ny = !state.varld || state.varld.width !== m.scalars.grid_width
      || state.varld.height !== m.scalars.grid_height;
    state.varld = new Varld(m);
    const [wM, hM] = extentM(state.varld.width, state.varld.height);
    const v = state.varld;
    kamera.setExtent(wM, hM, !v.oppen);
    if (v.oppen) {
      // Den öppna regionen (P10 steg 7): omlandet ritas bortom randen, och vid
      // omlandets kant tar himlen vid horisonten över. Kanten dras in två
      // celler, där uppslaget ännu inte klampas.
      const m = v.omlandM;
      atm.uniforms.uVarldR.value = 0;
      atm.uniforms.uKant.value.set((2 - m) * CELL_DX, (2 - m) * CELL_DZ,
        (v.width + m - 2) * CELL_DX, (v.height + m - 2) * CELL_DZ);
      atm.uniforms.uKantTon.value = Math.max(1, 0.25 * m * CELL_DX);
      state.konventioner.set("världen", `öppen region; bortom randen omlandet, ${(m * CELL_DX / 1000).toFixed(1)} km, utan biologi och med regionens medelfukt; därbortom himlen vid horisonten`);
      state.konventioner.set("randen", "randen ritas som en svag ljus linje");
    } else {
      atm.uniforms.uVarldR.value = 0.5 * Math.min(wM, hM);
      atm.uniforms.uKant.value.set(0, 0, 0, 0);
      state.konventioner.set("världen", `världen ritas en gång: bortom ${(0.5 * Math.min(wM, hM) / 1000).toFixed(1)} km (halva världen) tar himlen vid horisonten över`);
      state.konventioner.delete("randen");
    }
    if (state.terrang) {
      for (const n of state.terrang.nivaer) scene.remove(n);
      state.terrang = null;
      atm.uniforms.uSkuggaLage.value = 0;
    }
    if (state.vatten) { state.vatten.taBort(scene); state.vatten = null; }
    if (state.varld.hasTerrain) {
      if (rutnat) { scene.remove(rutnat); rutnat = null; state.konventioner.delete("rutnät"); }
      state.terrang = new Terrang(scene, state.varld, atm);
      state.vatten = new Vatten(scene, state.terrang);
      kamera.ground = (x, z) => state.terrang.hojdM(x, z);
      state.konventioner.set("yta", "ytan mellan cellcentrum (Catmull-Rom)");
      state.konventioner.set("mark", "markens färg ur fukt, förna och täckning");
      state.konventioner.set("vatten", "stranden mellan cellerna; vattnets dämpning, volymfärg och glitter");
      state.konventioner.set("norr", "norr = −z");
    } else {
      kamera.ground = () => 0;
      byggRutnat(wM, hM);
    }
    djur.setVarld(state.varld,
      state.terrang ? (x, z) => state.terrang.hojdM(x, z) : () => 0);
    flora.setVarld(state.varld, state.terrang);
    flora.begar(conn, true);
    if (ny) kamera.set({ x: wM / 2, z: hM / 2, y: 400, yaw: 0, pitch: -0.35 });
    begarRutor(true);
  },
  onTiles: (m) => {
    noteSelftest(m);
    if (state.varld) { state.varld.applyTiles(m); state.nyaRutor = true; }
    flora.plantrutor(m.blocks);
  },
  onFrame: (m) => {
    noteSelftest(m);
    state.frame = m;
    djur.ruta(m, performance.now());
    flora.ruta(m);
    if ("sol_deklination" in m.scalars) {
      state.sol = solen(m.scalars, state.klocka);
      atm.setSol(state.sol.riktning);
    }
  },
});
state.conn = conn;

// Rutorna efter avståndet från kameran; utan terräng hela världen i full
// upplösning, som självtestets sida.
let rutT = 0;
function begarRutor(nu = false) {
  const v = state.varld;
  if (!v) return;
  const t = performance.now();
  if (!nu && t - rutT < 500) return;
  rutT = t;
  if (state.terrang) conn.requestTiles(state.terrang.rutforfragan(kamera.pos));
  else {
    const [ntx, nty] = tileGrid(v.width, v.height);
    conn.requestTiles([[0, 0, ntx, nty, 0]]);
  }
}

document.addEventListener("keydown", (e) => {
  // Skärmbilden (0554), i båda vyerna.
  if (e.code === "KeyB") { if (!e.repeat) sparaBild(); return; }
  // Planeten från rymden och tillbaka (0526).
  if (e.code === "KeyP") { if (planet.aktiv) franPlaneten(); else tillPlaneten(false); return; }
  // Texten på och av, för en bild (H, 0526); konventionerna står då i bildtexten.
  if (e.code === "KeyH") { state.utanText = !state.utanText; textensSynlighet(); }
  if (planet.aktiv && e.code !== "BracketLeft" && e.code !== "BracketRight") return;
  // Markörerna över djuren på och av.
  if (e.code === "KeyM") {
    markorer.vaxla();
    if (markorer.pa) state.konventioner.set("markörer", "markörer över djuren (M): en lodrät linje på 36 bildpunkter från ryggen med id och våt massa; terrängen skymmer den del som ligger bakom en höjd, plantorna skymmer inte; en etikett som skulle täcka en närmare utelämnas");
    else state.konventioner.delete("markörer");
  }
  // Tillbaka till huvudkameran (0415).
  if (e.code === "KeyV" && kamera.foljer) slappDjur();
  // Cellnätet på och av (0360).
  if (e.code === "KeyN" && state.terrang) state.terrang.uNat.value = 1 - state.terrang.uNat.value;
  if (e.code === "BracketLeft" || e.code === "BracketRight") {
    state.klocka = (state.klocka + (e.code === "BracketLeft" ? -0.5 : 0.5) + 24) % 24;
    if (state.frame) {
      state.sol = solen(state.frame.scalars, state.klocka);
      atm.setSol(state.sol.riktning);
    }
  }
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
  // Födda och döda i regionen; in- och utvandrade över randen (0422).
  out.push(`t=${pad(f(s.t, 2), 8)}  tick=${s.tick}  djur=${pad(fauna, 4)}  födda=${pad(s.births_total, 6)}  döda=${pad(s.deaths_total, 6)}`
    + `  invandrade=${pad(s.invandrade_total ?? 0, 5)}  utvandrade=${pad(s.utvandrade_total ?? 0, 5)}`
    + (s.paused ? `  PAUS (${s.paused_by})` : ""));
  if (Tb && Tb.length) {
    let sum = 0, mn = Infinity, mx = -Infinity;
    for (const x of Tb) { sum += x; mn = Math.min(mn, x); mx = Math.max(mx, x); }
    out.push(`T(mean/min/max)=${pad(f(sum / Tb.length, 1), 5)}/${pad(f(mn, 1), 5)}/${pad(f(mx, 1), 5)}`);
  }
  let line = `flora_n=${pad(s.flora_n, 5)}  flora_mass=${f(s.flora_mass, 4)} kg`;
  const claimed = v && v.value("claimed");
  if (claimed) {
    // Bara regionens celler: den sexhörniga regionens ruta har utfyllnad (0339).
    let bare = 0, closed = 0, nc = 0;
    const mk = v.mask;
    for (let i = 0; i < claimed.length; i++) {
      if (mk && !mk[i]) continue;
      const c = claimed[i];
      bare += Math.min(1, Math.max(0, 1 - c)); closed += c >= 1 ? 1 : 0; nc++;
    }
    nc = Math.max(1, nc);
    line += `  mark: bar=${pad(f(100 * bare / nc, 1), 4)}%  slutna celler=${pad(f(100 * closed / nc, 1), 4)}%`;
  }
  out.push(line);
  if (v && v.hasTerrain && v.fields.wet_kind) {
    const wet = v.fields.wet_kind, soil = v.value("soil01");
    const mk = v.mask;
    let sea = 0, lake = 0, ch = 0, nc = 0;
    const land = [];
    for (let i = 0; i < wet.length; i++) {
      if (mk && !mk[i]) continue;
      nc++;
      const k = wet[i];
      if (k === WET_SEA) sea++; else if (k === WET_LAKE) lake++; else if (k === WET_CHANNEL) ch++;
      if (k === WET_LAND && soil) land.push(soil[i]);
    }
    const n = Math.max(1, nc);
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

// HUD:en räknas om några gånger i sekunden, inte varje bild: raderna går
// över hela världen.
let hudT = 0;
function hud(now) {
  const k = kamera.state;
  const kam = (kamera.foljer
    ? `ser med djur ${kamera.foljer.id}  öga x=${f(k.x, 0)} z=${f(k.z, 0)} y=${f(k.y, 1)} m   [mus: blicken  V: tillbaka till kameran]`
    : `kamera x=${f(k.x, 0)} z=${f(k.z, 0)} y=${f(k.y, 0)} m  ${k.fly ? "flyger" : "går"}`
      + `  fart ${f(k.speed, 0)} m/s`)
    + `  plantor ${flora.antal} nära, ${flora.antalMellan} längre bort   [klick: mus, eller välj djuret vid siktet  WASD  mellanslag/C  G  hjul  [ ] klockan  N nätet  M djuren  P planeten  H texten  B bild]`;
  const s = state.sol;
  const solrad = s ? `sol kl ${f(state.klocka, 1)} (konvention): höjd ${f(s.hojd * 180 / Math.PI, 1)}°  `
    + `dagslängd ${f(s.dagslangd, 1)} h  solsken ${f(100 * s.nN, 0)} % (visas, används inte)` : "";
  if (now - hudT > 400) { state.hud = hudLines(); hudT = now; }
  if (planet.aktiv) {
    state.konventioner.set("planeten", planet.konvention());
    hudEl.textContent = [state.status, ...state.hud, ...planet.hudRader(), solrad].join("\n");
    konvEl.textContent = "konvention: " + state.konventioner.get("planeten");
    return;
  }
  const bt = state.bildtid;
  const bildrad = `bild ${f(bt.ms, 1)} ms (${f(1000 / Math.max(bt.ms, 1e-3), 0)}/s), varav JavaScript ${f(bt.js, 1)} ms  grafik: ${state.grafik}`;
  hudEl.textContent = [state.status, ...state.hud, kam, solrad, bildrad].join("\n");
  konvEl.textContent = state.konventioner.size
    ? "konvention: " + [...state.konventioner.values()].join(" · ") : "";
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

// Moduler som ritar något registrerar en uppdatering per bild här.
state.uppdaterare = [];

let last = performance.now();
function loop(now) {
  const t0 = performance.now();
  const bt = state.bildtid;
  bt.ms = bt.ms ? 0.95 * bt.ms + 0.05 * (now - last) : now - last;
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (planet.aktiv) {
    planet.update(dt);
    if (state.frame && "sol_deklination" in state.frame.scalars) {
      planet.setSol(state.frame.scalars.sol_deklination, state.klocka);
    }
    planet.rita(renderer);
    state.ritade++;
    hud(now);
    bt.js = 0.95 * bt.js + 0.05 * (performance.now() - t0);
    requestAnimationFrame(loop);
    return;
  }
  kamera.update(dt);
  if (!kamera.foljer && kamera.pos.y > AUTO_KM * 1000 && state.varld && state.varld.oppen) {
    tillPlaneten(true);
  }
  atm.update(kamera.pos);
  if (state.terrang) {
    state.terrang.update(kamera.pos, state.nyaRutor);
    state.nyaRutor = false;
  }
  begarRutor();
  flora.begar(conn);
  flora.update();
  djur.update(now);
  // Följekameran i samma bilds öga (0420).
  kamera.foljSteg();
  // Djuret dog eller lämnade bilden: huvudkameran tar över (0415).
  if (!kamera.foljer && djur.foljd !== null) slappDjur();
  for (const u of state.uppdaterare) u(dt, now);
  flora.skugga(renderer);
  renderer.render(scene, kamera.cam);
  markorer.rita();
  state.ritade++;
  hud(now);
  bt.js = 0.95 * bt.js + 0.05 * (performance.now() - t0);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
