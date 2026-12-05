// djur.js — djuren (docs/bilden.md 13.2, docs/djurens-anatomi.md 4, P9 B5).
//
// Kroppen ritas ur sina delar efter förlagan (`djurets_forlaga.py`, beslutad
// 4 december). Måtten räknas här ur bildrutans kroppsdelar (protokoll 26):
// ramen (den magra våta massan vid kroppens topp), den magra massan, reserven,
// fostret, predationen och askandelen. Förlagans regler, i korthet:
//   - bålens längd följer ramen; omfånget följer det som finns i bålen nu
//     (det magra, reserven och fostret), så ett fett djur bär fettet på samma
//     skelett och ett avmagrat blir smalare men inte kortare;
//   - steget är Heglund & Taylors λ = 0,325 · M^0,352 m och benets längd λ/2;
//     höften står på Pontzers höjd 0,104 · M^0,472 m (0380), så små djur
//     står hukade;
//   - benet är tre segment i sicksack, och dess bredd följer av benens
//     volymandel; askandelen gör de nedre delarna grövre;
//   - halsen är så lång att munnen når marken på räckvidden
//     `0,5 · (M/60)^⅓` m när djuret betar, och följer alltså benen;
//   - vapnet ger en bredare skalle, nosen är lika lång.
// Konventionerna (K nedan) är förlagans och står i anatomin.
//
// Ståplatsen, djurets punkt i modellen, är bålens mitt (anatomin 4.4).
//
// Hållningen följer det vinnande anspråket, som konvention: födosök med
// huvudet nere och benen böjda, annars stående. Benen går i trav (diagonala
// par i fas) med en cykel per steglängd tillryggalagd sträcka, så att benen
// följer marken vid varje uppspelningstakt. En ruta som flyttar djuret mer än
// en femtedels cykel per bildruta tar bara en femtedel, så att benen inte
// stroboskoperar när servern går fort (konvention).
//
// En unge som diar ritas tätt intill sin mor (`fauna_mor`), med moderns
// riktning, eftersom modellen har den på moderns plats.
//
// Detaljnivåerna (bilden 13.2): inom NARA m ritas bål, huvud med nos, hals,
// svans och benen som tre segment med leder och tassar; längre bort bål,
// huvud, hals och benen som ett segment var. Färgen är förlagans brunt, med en
// ton ur id ±20 % som plantornas.
//
// Skuggan: delarna ritas också i plantornas skuggkarta (flora.js, 0355), så
// att djuren skuggar och skuggas inom 50 m från kameran.
//
// Rörelsen. En bildruta kommer per tick eller glesare, och vid 2048² kan en
// tick ta sekunder. Djuren ritas därför en bit bakåt i modellens tid: sidan
// har en egen uppspelningsklocka i tick, som går med den uppskattade
// tickfarten och styrs mjukt mot den senaste ticken minus en och en halv
// ruta. Ett djur ritas där det var mellan de två rutor som omger klockans
// tick, interpolerat per organism-id (slotar återanvänds, id aldrig).
// Klockan går i tick och inte efter rutornas ankomst, eftersom rutorna kommer
// i skurar när sidan avkodar flera i taget; med ankomsttiden tog ett djur ett
// helt rutsteg på en bild (prövat i 0312). Ett djur som saknas i den tidigare
// rutan (fött) ritas där det först syns; ett som saknas i den senare (dött)
// ritas inte. När servern är pausad går klockan fram till den senaste ticken,
// så att bilden visar det pausade läget. Förflyttningen
// tas längs torusens kortaste väg, och djuret ritas i den kopia av världen
// som ligger närmast kameran.

import * as THREE from "three";
import { METER_PER_ENHET, periodM } from "./geometri.js";
import { GLSL_LJUS } from "./terrang.js";

// --- förlagan --------------------------------------------------------------

const GRAD = Math.PI / 180;
// Förlagans konventioner (djurets_forlaga.py, KONV).
const K = {
  densitet: 1000,
  andel_bal: 0.74, andel_huvud: 0.07, andel_hals: 0.03, andel_ben: 0.14, andel_svans: 0.02,
  bal_hojd: 0.40, bal_bredd: 0.36, huvud_bredd: 0.60,
  svang: 30 * GRAD, stod: 0.5, svans_langd: 0.45,
  bete_huk: 0.80, bete_psi: -65 * GRAD, s_ref: 0.25,
};
const REF_FETT = 0.08;          // fettets andel i ramens referenskropp
const VAPEN_ANDEL = 0.03;       // metabolismen 11
const STA_PHI = 18 * GRAD, STA_PSI = -12 * GRAD;   // halsen och huvudet stående
const BAK = [35 * GRAD, -40 * GRAD, 15 * GRAD];    // lår, underben, mellanfot
const FRAM = [-28 * GRAD, 10 * GRAD, 2 * GRAD];    // överarm, underarm, mellanhand
const BAK_PROFIL = [1.3, 0.36, 0.22, 0.17];        // bredden vid lederna, höft → tå
const FRAM_PROFIL = [1.0, 0.32, 0.20, 0.17];
// Konventioner i rymden, som förlagan inte ritar (den är en profil):
const BEN_SIDA = 0.25;          // benens avstånd från mittlinjen mot bålens bredd
const LYFT = 0.12;              // tassens lyft i svängfasen mot höftens höjd
const NARA = 30;                // m, närbandets gräns
const MAX_CYKEL = 0.2;          // cykler per bildruta, högst
const FODOSOK = 6;              // index i FAUNA_CLAIMS (viewframe.py)

const stegM = (M) => (1.09 * M ** 0.222) / (3.35 * M ** -0.130);
const rackviddM = (M) => 0.5 * Math.cbrt(M / 60);
const benLangd = (lam) => K.stod * lam / (2 * Math.sin(K.svang));
const hoftHojd = (M) => 0.1044 * M ** 0.472;   // förlagans `hoft_hojd` (Pontzer 2007)

// Delarnas mått i meter ur kroppens delar i kg (förlagans `kropp`). Ramen är
// den magra massan vid toppen; ramens massa M är den vid referensfettet.
export function kropp(ram, mager, reserv, foster, pred, s) {
  const rho = K.densitet;
  ram = Math.max(1e-3, ram);
  mager = Math.max(1e-4, Math.min(mager, ram));
  const M = ram / (1 - REF_FETT);
  const V_lp = ram / rho;
  const V_bal_ref = (K.andel_bal * ram + REF_FETT * M) / rho;
  const L = Math.cbrt(V_bal_ref / (Math.PI / 6 * K.bal_hojd * K.bal_bredd));
  const V_bal = (K.andel_bal * mager + Math.max(0, reserv) + Math.max(0, foster)) / rho;
  const omf = Math.sqrt(V_bal / V_bal_ref);
  const lam = stegM(M);
  const h = hoftHojd(M), lBen = benLangd(lam);
  const V_huv = K.andel_huvud * V_lp + VAPEN_ANDEL * pred * ram / rho;
  const hb = K.huvud_bredd * (1 + 0.15 * pred);
  const Lh = Math.cbrt(V_huv / (Math.PI / 6 * hb * hb));
  const k = {
    M, L, lam, h, Lh, huvB: hb * Lh, nos: 0.62 * Lh, r: rackviddM(M), s,
    H: K.bal_hojd * L * omf, W: K.bal_bredd * L * omf,
    Href: K.bal_hojd * L, Wref: K.bal_bredd * L,
    Vben: K.andel_ben * V_lp / 4, Vhals: K.andel_hals * V_lp, Vsvans: K.andel_svans * V_lp,
    svans: K.svans_langd * L,
  };
  // Halsen ur betet (förlagans `hals_ur_betet`), på ramens bål.
  const hc = K.bete_huk * h, cy = hc + 0.05 * k.Href;
  const bx = 0.40 * L, by = cy + 0.15 * k.Href;
  const wx = Math.cos(K.bete_psi), wy = Math.sin(K.bete_psi);
  const a = 0.2 * Lh + k.nos;
  const nx = k.r - a * wx, ny = 0.004 - a * wy;
  k.Lhals = Math.hypot(nx - bx, ny - by);
  k.phiBete = Math.atan2(ny - by, nx - bx);
  k.dHals = Math.sqrt(4 * k.Vhals / (Math.PI * k.Lhals));
  // Benen: segmenten så att lodsumman vid grundvinklarna är benets längd,
  // bredden ur volymen. Stående böjs benet till höftens höjd h.
  const cs = (v) => v.reduce((t, x) => t + Math.cos(x), 0);
  k.sb = lBen / cs(BAK); k.sf = lBen / cs(FRAM);
  const f = Math.sqrt(s / K.s_ref);
  k.pb = BAK_PROFIL.map((x, i) => (i ? x * f : x));
  k.pf = FRAM_PROFIL.map((x, i) => (i ? x * f : x));
  const q = (seg, p) => {
    let v = 0;
    for (let i = 0; i < 3; i++) v += Math.PI / 12 * seg * (p[i] * p[i] + p[i] * p[i + 1] + p[i + 1] * p[i + 1]);
    return Math.sqrt(k.Vben / v);
  };
  k.qb = q(k.sb, k.pb); k.qf = q(k.sf, k.pf);
  return k;
}

// Benets kedja från leden, i profilplanet (x framåt, y uppåt). Vinklarna
// skalas med en böjfaktor b som i förlagans `zick`.
function kedja(seg, vink, b, ut) {
  let x = 0, y = 0;
  ut[0] = 0; ut[1] = 0;
  for (let i = 0; i < 3; i++) {
    const v = vink[i], a = Math.sign(v) * Math.min(1.5, b * Math.abs(v));
    x += seg * Math.sin(a); y -= seg * Math.cos(a);
    ut[2 * i + 2] = x; ut[2 * i + 3] = y;
  }
  return ut;
}

// Böjfaktorn där foten står hc under leden (förlagans `zick`).
function bojning(seg, vink, hc) {
  let lo = 0, hi = 3;
  for (let n = 0; n < 30; n++) {
    const b = 0.5 * (lo + hi);
    let y = 0;
    for (const v of vink) y += seg * Math.cos(Math.min(1.5, b * Math.abs(v)));
    if (y > hc) lo = b; else hi = b;
  }
  return 0.5 * (lo + hi);
}

// Benet med foten i (tx, ty) från leden: böjningen ger kedjans längd, och
// kedjan vrids kring leden så att foten hamnar där.
const _k = new Float64Array(8);
function benet(seg, vink, tx, ty, ut) {
  const d = Math.hypot(tx, ty);
  let lo = 0, hi = 3, b = 0;
  for (let n = 0; n < 24; n++) {
    b = 0.5 * (lo + hi);
    kedja(seg, vink, b, _k);
    if (Math.hypot(_k[6], _k[7]) > d) lo = b; else hi = b;
  }
  kedja(seg, vink, b, _k);
  const vr = Math.atan2(ty, tx) - Math.atan2(_k[7], _k[6]);
  const c = Math.cos(vr), s = Math.sin(vr);
  for (let i = 0; i < 4; i++) {
    const x = _k[2 * i], y = _k[2 * i + 1];
    ut[2 * i] = c * x - s * y; ut[2 * i + 1] = s * x + c * y;
  }
  return ut;
}

// --- ritningen ---------------------------------------------------------------

// Förlagans färg (176, 138, 99) i sRGB, som linjärt albedo.
const ALBEDO = [176, 138, 99].map((c) => ((c / 255 + 0.055) / 1.055) ** 2.4);

// Cylindern går från y = 0 till 1 med radien 1 och smalnar mot aTaper i toppen;
// klotet har aTaper = 1. aTon är tonen ur id.
const VERT = /* glsl */ `
attribute float aTaper;
attribute float aTon;
varying vec3 vW;
varying vec3 vN;
varying float vTon;
void main() {
  vec3 p = position;
  p.xz *= mix(1.0, aTaper, clamp(p.y, 0.0, 1.0));
  vec4 w = modelMatrix * instanceMatrix * vec4(p, 1.0);
  vW = w.xyz;
  vN = normalize(transpose(inverse(mat3(modelMatrix * instanceMatrix))) * normal);
  vTon = aTon;
  gl_Position = projectionMatrix * viewMatrix * w;
}
`;
const FRAG = /* glsl */ `
${GLSL_LJUS}
uniform vec3 uAlbedo;
varying vec3 vW;
varying vec3 vN;
varying float vTon;
void main() {
  vec3 col = uAlbedo * vTon * ljusAv(normalize(vN), vW);
  gl_FragColor = vec4(iLuft(col, vW), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// Bålen: djupare vid bröstet och indragen mot ljumsken (förlagans `former_bal`).
function balGeometri() {
  const g = new THREE.SphereGeometry(1, 24, 14);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const c = p.getX(i), y = p.getY(i);
    p.setY(i, y < 0 ? y * (1 + 0.14 * c - 0.04) : y * (1 - 0.06 * c));
  }
  g.computeVertexNormals();
  return g;
}

function cylinder() {
  const g = new THREE.CylinderGeometry(1, 1, 1, 10, 1, false);
  g.translate(0, 0.5, 0);
  return g;
}

// Skuggkartans djup: bara positionen räknas (flora.js, SKUGGA_DJUP_FRAG).
const SKUGGA_FRAG = /* glsl */ `void main() { gl_FragColor = vec4(1.0); }`;

// En samling instanser av en geometri, med matris, avsmalning och ton. Med
// en skuggscen får samlingen en tvilling där, med samma geometri och samma
// instansmatriser, som skuggkartan ritas ur.
class Delar {
  constructor(scene, geo, mat) {
    this.scene = scene; this.geo = geo; this.mat = mat;
    this.mesh = null; this.n = 0;
    this.skuggScen = null; this.skuggMat = null; this.skugga = null;
    this._kapacitet(1024);
  }
  kastaSkugga(skuggScen, skuggMat) {
    this.skuggScen = skuggScen; this.skuggMat = skuggMat;
    this._tvilling();
  }
  _tvilling() {
    if (this.skugga) { this.skuggScen.remove(this.skugga); this.skugga.dispose(); this.skugga = null; }
    if (!this.skuggScen) return;
    this.skugga = new THREE.InstancedMesh(this.geo, this.skuggMat, this.taper.length);
    this.skugga.instanceMatrix = this.mesh.instanceMatrix;
    this.skugga.frustumCulled = false;
    this.skugga.count = this.mesh.count;
    this.skuggScen.add(this.skugga);
  }
  _kapacitet(n) {
    if (this.mesh) { this.scene.remove(this.mesh); this.mesh.dispose(); }
    this.taper = new Float32Array(n);
    this.ton = new Float32Array(n);
    this.geo.setAttribute("aTaper", new THREE.InstancedBufferAttribute(this.taper, 1));
    this.geo.setAttribute("aTon", new THREE.InstancedBufferAttribute(this.ton, 1));
    this.mesh = new THREE.InstancedMesh(this.geo, this.mat, n);
    this.mesh.frustumCulled = false;
    this.mesh.count = 0;
    this.scene.add(this.mesh);
    this._tvilling();
  }
  borja() { this.n = 0; }
  // Kolumnerna a, b, c och punkten o, i världen.
  lagg(a, b, c, o, taper, ton) {
    if (this.n >= this.taper.length) {
      const gammal = this.mesh, n = this.taper.length;
      const m = gammal.instanceMatrix.array.slice(0, 16 * n);
      const t = this.taper.slice(), tn = this.ton.slice();
      this._kapacitet(2 * n);
      this.mesh.instanceMatrix.array.set(m);
      this.taper.set(t); this.ton.set(tn);
    }
    const e = this.mesh.instanceMatrix.array, j = 16 * this.n;
    e[j] = a[0]; e[j + 1] = a[1]; e[j + 2] = a[2]; e[j + 3] = 0;
    e[j + 4] = b[0]; e[j + 5] = b[1]; e[j + 6] = b[2]; e[j + 7] = 0;
    e[j + 8] = c[0]; e[j + 9] = c[1]; e[j + 10] = c[2]; e[j + 11] = 0;
    e[j + 12] = o[0]; e[j + 13] = o[1]; e[j + 14] = o[2]; e[j + 15] = 1;
    this.taper[this.n] = taper; this.ton[this.n] = ton;
    this.n++;
  }
  sluta() {
    this.mesh.count = this.n;
    if (this.skugga) this.skugga.count = this.n;
    this.mesh.instanceMatrix.needsUpdate = true;
    this.geo.attributes.aTaper.needsUpdate = true;
    this.geo.attributes.aTon.needsUpdate = true;
  }
}

const SPARADE = 8;   // bildrutor i bufferten

function vinkelMix(a, b, t) {
  let d = b - a;
  d -= 2 * Math.PI * Math.round(d / (2 * Math.PI));
  return a + d * t;
}

// Tonen ur id, ±20 % (konvention, som plantornas).
function ton(id) {
  let x = (id >>> 0) ^ Math.floor(id / 4294967296);
  x = Math.imul(x ^ (x >>> 16), 0x45d9f3b) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x45d9f3b) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return 0.8 + 0.4 * (x / 4294967296);
}

// Bildrutans post per djur.
const X = 0, Z = 1, RIKT = 2, RAM = 3, MAGER = 4, RESERV = 5, FOSTER = 6, PRED = 7, ASKA = 8,
      ANSPRAK = 9, MOR = 10;

export class Djur {
  constructor(scene, atm, kamera) {
    this.scene = scene;
    this.atm = atm;
    this.kamera = kamera;
    this.rutor = [];          // {t, tick, karta: id → post}
    this.spelTick = null;     // uppspelningsklockan, tick
    this.takt = 0;            // uppskattade tick per sekund
    this.senast = null;       // förra uppdateringens tid, ms
    this.ground = () => 0;
    this.wM = 1; this.hM = 1;
    this.mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG,
      uniforms: { ...atm.uniforms, uKamera: { value: kamera.pos }, uAlbedo: { value: new THREE.Vector3(...ALBEDO) } },
    });
    this.bal = new Delar(scene, balGeometri(), this.mat);
    this.klot = new Delar(scene, new THREE.SphereGeometry(1, 12, 8), this.mat);
    this.cyl = new Delar(scene, cylinder(), this.mat);
    this.skuggMat = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: SKUGGA_FRAG });
    this.antal = 0;
    this.spar = null;         // {id, punkter: [[t, x, z, tick]]} för prov
    // Per id: kroppen, hållningen och gångcykeln mellan bildrutorna.
    this.till = new Map();
    this._ben = new Float64Array(8);
    // Djuret vars ögon kameran sitter i (kamera.js, 0415), och ögats plats
    // och riktning i den senaste bilden.
    this.foljd = null;
    this.oga = null;
  }

  // Djuren kastar skugga i plantornas skuggkarta (flora.js, 0355): samma
  // kamera mot solen och samma jämförelse i ljusAv, så att ett djur skuggar
  // marken, plantorna, andra djur och sig självt.
  kastaSkugga(skuggScen) {
    for (const d of [this.bal, this.klot, this.cyl]) d.kastaSkugga(skuggScen, this.skuggMat);
  }

  setVarld(varld, ground) {
    [this.wM, this.hM] = periodM(varld);
    this.ground = ground;
    this.rutor = [];
    this.spelTick = null;
    this.till.clear();
    this.lage = null;
  }

  // En ny bildruta, med ankomsttiden.
  ruta(m, t) {
    const a = m.arrays, id = a.fauna_id, n = id ? id.length : 0;
    const karta = new Map();
    for (let i = 0; i < n; i++) {
      const massa = a.fauna_massa_kg ? a.fauna_massa_kg[i] : 1;
      karta.set(Number(id[i]), [
        a.fauna_x[i] * METER_PER_ENHET, a.fauna_y[i] * METER_PER_ENHET, a.fauna_heading[i],
        a.fauna_ram_kg ? a.fauna_ram_kg[i] : 0.75 * massa,
        a.fauna_mager_kg ? a.fauna_mager_kg[i] : 0.75 * massa,
        a.fauna_reserv_kg ? a.fauna_reserv_kg[i] : 0.15 * massa,
        a.fauna_foster_kg ? a.fauna_foster_kg[i] : 0,
        a.fauna_predation ? a.fauna_predation[i] : 0,
        a.fauna_askandel ? a.fauna_askandel[i] : K.s_ref,
        a.fauna_claim ? a.fauna_claim[i] : 0,
        a.fauna_mor ? Number(a.fauna_mor[i]) : -1,
      ]);
    }
    const tick = m.scalars.tick, R = this.rutor, sista = R[R.length - 1];
    this.pausad = !!m.scalars.paused;
    // Samma tick igen (pausad server): ingen ny punkt i tiden.
    if (sista && tick <= sista.tick) {
      if (tick === sista.tick) sista.karta = karta;
      else { this.rutor = []; this.spelTick = null; }   // ny körning eller ny anslutning
      if (tick === sista.tick) return;
    }
    this.rutor.push({ t, tick, karta });
    if (this.rutor.length > SPARADE) this.rutor.shift();
    // Tickfarten över hela bufferten: skurarna jämnas ut.
    const F = this.rutor[0], L = this.rutor[this.rutor.length - 1];
    if (L.t - F.t > 300) this.takt = (L.tick - F.tick) / ((L.t - F.t) / 1000);
  }

  // Klockans tick och de två rutor som omger den.
  _par(nu) {
    const R = this.rutor;
    if (R.length === 0) return null;
    const dt = this.senast === null ? 0 : Math.min(0.25, (nu - this.senast) / 1000);
    this.senast = nu;
    this._dt = dt;
    const L = R[R.length - 1];
    const perRuta = R.length > 1 ? (L.tick - R[0].tick) / (R.length - 1) : 1;
    const lag = 1.5 * Math.max(1, perRuta);
    // Pausad server: klockan går fram till det pausade läget.
    const mal = this.pausad ? L.tick : L.tick - lag;
    if (this.spelTick === null || Math.abs(mal - this.spelTick) > 6 * lag) this.spelTick = mal;
    else {
      const fart = this.takt * Math.min(2.5, Math.max(0.25, 1 + (mal - this.spelTick) / lag));
      this.spelTick = Math.min(L.tick, this.spelTick + fart * dt);
    }
    const tk = this.spelTick;
    if (R.length === 1 || tk <= R[0].tick) return [R[0], R[0], 0];
    for (let i = R.length - 1; i > 0; i--) {
      if (R[i - 1].tick <= tk) {
        if (tk >= R[i].tick) return [R[i], R[i], 0];
        return [R[i - 1], R[i], (tk - R[i - 1].tick) / (R[i].tick - R[i - 1].tick)];
      }
    }
    return [R[0], R[0], 0];
  }

  update(nu) {
    const par = this._par(nu);
    for (const d of [this.bal, this.klot, this.cyl]) d.borja();
    if (!par) { for (const d of [this.bal, this.klot, this.cyl]) d.sluta(); this.antal = 0; this.lage = null; return; }
    const [A, B, s] = par;
    const k = this.kamera.pos, wM = this.wM, hM = this.hM, dt = this._dt || 0;

    // Första varvet: plats, riktning och kropp per djur.
    const lage = new Map();
    for (const [id, b] of B.karta) {
      const a = A.karta.get(id) || b;
      let dx = b[X] - a[X], dz = b[Z] - a[Z];
      dx -= wM * Math.round(dx / wM);
      dz -= hM * Math.round(dz / hM);
      let x = a[X] + dx * s, z = a[Z] + dz * s;
      x += wM * Math.round((k.x - x) / wM);
      z += hM * Math.round((k.z - z) / hM);
      let t = this.till.get(id);
      // Kroppen räknas om när rutan är ny; massorna ändras långsamt.
      if (!t || t.ruta !== B) {
        const kr = kropp(b[RAM], b[MAGER], b[RESERV], b[FOSTER], b[PRED], b[ASKA]);
        if (!t) t = { x, z, cykel: Math.random(), amp: 0, bete: b[ANSPRAK] === FODOSOK ? 1 : 0, ton: ton(id) };
        t.k = kr; t.ruta = B;
      }
      this.till.set(id, t);
      lage.set(id, { x, z, rikt: vinkelMix(a[RIKT], b[RIKT], s), t, b });
    }
    // En unge som diar står tätt intill sin mor, med hennes riktning.
    for (const [, L] of lage) {
      const mor = L.b[MOR] >= 0 ? lage.get(L.b[MOR]) : null;
      if (!mor) continue;
      const sida = 0.5 * mor.t.k.W + 0.5 * L.t.k.W + 0.02;
      L.rikt = mor.rikt;
      L.x = mor.x - Math.sin(mor.rikt) * sida;
      L.z = mor.z + Math.cos(mor.rikt) * sida;
    }

    let n = 0;
    for (const [id, L] of lage) {
      const t = L.t, kr = t.k;
      // Gångcykeln drivs av sträckan, hållningen glider mot anspråkets.
      const vag = Math.hypot(L.x - t.x, L.z - t.z);
      t.x = L.x; t.z = L.z;
      // Ett hopp över torusens rand eller till en annan kopia är ingen sträcka.
      if (vag < 0.5 * Math.min(wM, hM)) t.cykel += Math.min(MAX_CYKEL, vag / kr.lam);
      const fart = dt > 0 ? vag / dt : 0;
      const ampMal = fart > 0.02 ? 1 : 0;
      t.amp += (ampMal - t.amp) * Math.min(1, 4 * dt);
      const beteMal = L.b[ANSPRAK] === FODOSOK ? 1 : 0;
      t.bete += (beteMal - t.bete) * Math.min(1, 2 * dt);
      const nara = Math.hypot(L.x - k.x, L.z - k.z, this.ground(L.x, L.z) - k.y) < NARA;
      const egen = id === this.foljd;
      this._rita(L.x, L.z, this.ground(L.x, L.z), L.rikt, kr, t, nara, egen);
      if (egen) this.oga = this._oga(L.x, L.z, this.ground(L.x, L.z), L.rikt, kr, t);
      if (this.spar && id === this.spar.id) this.spar.punkter.push([nu, L.x, L.z, this.spelTick, s]);
      n++;
    }
    if (this.foljd !== null && !lage.has(this.foljd)) this.oga = null;
    // Djur som inte finns längre glöms.
    if (this.till.size > 2 * lage.size + 64) for (const id of this.till.keys()) if (!lage.has(id)) this.till.delete(id);
    for (const d of [this.bal, this.klot, this.cyl]) d.sluta();
    this.antal = n;
    // De ritade platserna, för markörerna (markorer.js).
    this.lage = lage;
  }

  // Ögat hos djuret kameran följer (0415), i världen: huvudets mitt flyttad
  // en fjärdedel av huvudets längd framåt och en tredjedel av dess bredd uppåt
  // längs huvudet (konvention; förlagan ritar inga ögon). Huvudet sänks när
  // djuret betar, och ögat följer med.
  _oga(X0, Z0, Y0, rikt, kr, t) {
    const fx = Math.cos(rikt), fz = Math.sin(rikt);
    const g = t.bete;
    const hc = kr.h * (1 - (1 - K.bete_huk) * g);
    const phi = STA_PHI + (kr.phiBete - STA_PHI) * g;
    const psi = STA_PSI + (K.bete_psi - STA_PSI) * g;
    const cy = hc + 0.05 * kr.Href;
    const hbx = 0.40 * kr.L, hby = cy + 0.15 * kr.Href;
    const nex = hbx + kr.Lhals * Math.cos(phi), ney = hby + kr.Lhals * Math.sin(phi);
    const wx = Math.cos(psi), wy = Math.sin(psi);
    const ex = nex + 0.45 * kr.Lh * wx - 0.33 * kr.huvB * wy;
    const ey = ney + 0.45 * kr.Lh * wy + 0.33 * kr.huvB * wx;
    return { x: X0 + fx * ex, y: Y0 + ey, z: Z0 + fz * ex, rikt };
  }

  // Ett djur: profilens punkter (x framåt, y uppåt, z åt sidan) i världen.
  // `egen` är djuret kameran sitter i: dess hals, huvud och nos ritas inte,
  // eftersom ögat sitter i huvudet (0415).
  _rita(X0, Z0, Y0, rikt, kr, t, nara, egen = false) {
    const fx = Math.cos(rikt), fz = Math.sin(rikt);       // framåt
    const sx = -Math.sin(rikt), sz = Math.cos(rikt);      // åt sidan
    const P = (x, y, z) => [X0 + fx * x + sx * z, Y0 + y, Z0 + fz * x + sz * z];
    const V = (x, y, z) => [fx * x + sx * z, y, fz * x + sz * z];
    const tn = t.ton;
    const g = t.bete;
    const hc = kr.h * (1 - (1 - K.bete_huk) * g);
    const phi = STA_PHI + (kr.phiBete - STA_PHI) * g;
    const psi = STA_PSI + (K.bete_psi - STA_PSI) * g;
    const L = kr.L, cy = hc + 0.05 * kr.Href;

    // Bålen.
    this.bal.lagg(V(0.5 * L, 0, 0), [0, 0.5 * kr.H, 0], V(0, 0, 0.5 * kr.W), P(0, cy, 0), 1, tn);

    // Halsen och huvudet.
    const hbx = 0.40 * L, hby = cy + 0.15 * kr.Href;
    const nex = hbx + kr.Lhals * Math.cos(phi), ney = hby + kr.Lhals * Math.sin(phi);
    const wx = Math.cos(psi), wy = Math.sin(psi);
    const Cx = nex + 0.2 * kr.Lh * wx, Cy = ney + 0.2 * kr.Lh * wy;
    if (!egen) {
      this._segment(P(hbx, hby, 0), P(nex, ney, 0), 0.75 * kr.dHals, 0.5, tn);
      this.klot.lagg(V(0.42 * kr.Lh * wx, 0.42 * kr.Lh * wy, 0), V(-0.5 * kr.huvB * wy, 0.5 * kr.huvB * wx, 0),
                     V(0, 0, 0.5 * kr.huvB), P(Cx, Cy, 0), 1, tn);
    }
    if (nara) {
      if (!egen) {
        this.klot.lagg(V(0.375 * kr.dHals, 0, 0), [0, 0.375 * kr.dHals, 0], V(0, 0, 0.375 * kr.dHals),
                       P(nex, ney, 0), 1, tn);
        this._segment(P(Cx, Cy, 0), P(Cx + kr.nos * wx, Cy + kr.nos * wy, 0), 0.40 * kr.huvB, 0.4, tn);
      }
      // Svansen: förlagans båge i tre delar.
      const sl = kr.svans, dm = Math.sqrt(4 * kr.Vsvans / (Math.PI * sl));
      const b0x = -0.47 * L, b0y = cy + 0.18 * kr.H;
      const c1x = b0x - 0.55 * sl, c1y = b0y + 0.05 * sl, b1x = b0x - 0.9 * sl, b1y = b0y - 0.30 * sl;
      let px = b0x, py = b0y;
      for (let i = 1; i <= 3; i++) {
        const u = i / 3, v = 1 - u;
        const qx = v * v * b0x + 2 * v * u * c1x + u * u * b1x, qy = v * v * b0y + 2 * v * u * c1y + u * u * b1y;
        const r0 = 0.5 * dm * (1.5 - (i - 1) / 3), r1 = 0.5 * dm * (1.5 - u);
        this._segment(P(px, py, 0), P(qx, qy, 0), r0, r1 / r0, tn);
        px = qx; py = qy;
      }
    }

    // Benen i trav: vänster fram och höger bak i fas, de andra en halv cykel efter.
    const ben = [
      [0.30 * L, +1, kr.sf, FRAM, kr.pf, kr.qf, 0.0],
      [0.30 * L, -1, kr.sf, FRAM, kr.pf, kr.qf, 0.5],
      [-0.34 * L, +1, kr.sb, BAK, kr.pb, kr.qb, 0.5],
      [-0.34 * L, -1, kr.sb, BAK, kr.pb, kr.qb, 0.0],
    ];
    const zs = BEN_SIDA * kr.Wref;
    for (const [lx, sida, seg, vink, prof, q, fas] of ben) {
      const z = sida * zs;
      // Foten stående, och förskjutningen i steget.
      kedja(seg, vink, bojning(seg, vink, hc), _k);
      const e0 = _k[6];
      const p = (((t.cykel + fas) % 1) + 1) % 1;
      let dx, lyft = 0;
      if (p < K.stod) dx = kr.lam / 4 * (1 - 2 * p / K.stod);
      else {
        const u = (p - K.stod) / (1 - K.stod);
        dx = -kr.lam / 4 * Math.cos(Math.PI * u);
        lyft = LYFT * kr.h * Math.sin(Math.PI * u);
      }
      dx *= t.amp; lyft *= t.amp;
      const tx = e0 + dx, ty = -hc + lyft;
      if (nara) {
        const pts = benet(seg, vink, tx, ty, this._ben);
        const Q = (i) => P(lx + pts[2 * i], hc + pts[2 * i + 1], z);
        for (let i = 0; i < 3; i++) {
          this._segment(Q(i), Q(i + 1), 0.5 * q * prof[i], prof[i + 1] / prof[i], tn);
        }
        for (let i = 0; i < 4; i++) {
          const r = 0.5 * q * prof[i];
          this.klot.lagg(V(r, 0, 0), [0, r, 0], V(0, 0, r), Q(i), 1, tn);
        }
        // Tassen: en kort platta framåt från foten.
        const f = q * prof[3], fot = Q(3);
        this.klot.lagg(V(1.0 * f, 0, 0), [0, 0.35 * f, 0], V(0, 0, 0.5 * f),
                       [fot[0] + fx * 0.6 * f, fot[1] + 0.25 * f, fot[2] + fz * 0.6 * f], 1, tn);
      } else {
        // Längre bort: benet som ett segment från leden till foten.
        this._segment(P(lx, hc, z), P(lx + tx, hc + ty, z), 0.5 * q * prof[0] * 0.6, 0.4, tn);
      }
    }
  }

  // En avsmalnande cylinder från p0 till p1 med radien r0 vid p0.
  _segment(p0, p1, r0, taper, tn) {
    const yx = p1[0] - p0[0], yy = p1[1] - p0[1], yz = p1[2] - p0[2];
    const l = Math.hypot(yx, yy, yz) || 1e-9;
    const ux = yx / l, uy = yy / l, uz = yz / l;
    // En vektor vinkelrät mot axeln, och den tredje ur kryssprodukten.
    let ax, ay, az;
    if (Math.abs(uy) < 0.9) { ax = uz; ay = 0; az = -ux; } else { ax = 0; ay = -uz; az = uy; }
    const an = Math.hypot(ax, ay, az);
    ax /= an; ay /= an; az /= an;
    // a × u, så att basen (a, u, b) är högerhänt och framsidorna vänder utåt.
    const bx = ay * uz - az * uy, by = az * ux - ax * uz, bz = ax * uy - ay * ux;
    this.cyl.lagg([ax * r0, ay * r0, az * r0], [yx, yy, yz], [bx * r0, by * r0, bz * r0], p0, taper, tn);
  }
}
