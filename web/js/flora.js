// flora.js — plantorna i när- och mellanbandet (docs/bilden.md 9.6, 9.10,
// 9.11; P9 C1 och C4).
//
// Varje planta ritas för sig, ur samma tal i båda banden: plats, höjd L och
// kronradie r i meter (`vaxtgeometri`), bladandel, struktur och en ton ur id.
// - Närbandet (0–300 m) kommer i bildrutan (protokoll 16), en cirkel kring
//   kameran som sidan ber om med `nara` när kameran flyttat sig 25 m.
// - Mellanbandet (till 1,5 km) kommer i rutor (`plantrutor`, protokoll 17),
//   som servern förnyar högst var 4:e sekund. Formerna är desamma, med färre
//   trianglar.
// Banden byts av med dithering över 240–300 m: varje pixel ritas av precis
// ett av banden. Mellanbandet tonas ut på samma sätt över 1,3–1,5 km. Dess
// rutor packas upp ur en kö, högst 4 ms per bild (markhöjden kostar 0,1 µs
// per planta, 46 ms för en hel 256²-värld på en gång), och instanserna byggs
// om när kön är tom. Mellanbandet ritar inga stammar: en stam på 0,1 m är
// under en bildpunkt bortom 300 m.
//
// Plantan ritas som de skott den består av (0344–0346). Modellen ger höjden
// (skottets ärvda höjd, `phenotype.skott_hojd`), antalet skott
// (`viewframe.skott_antal`, protokoll 21) och plantans del av cellens täckta
// yta (radien r ur `vaxtgeometri`). Resten är konvention:
// - plantan är en fläck med radien r, och i den står upp till K ritade
//   element, lika många som skotten om de är färre. Elementen ligger i en
//   gyllene spiral över fläcken, och varje element står för n/K skott. Inom
//   60 m ritas plantorna med K = 8 element om fem strån, som glesnar till 3
//   mellan 15 och 50 m; bortom 60 m och i mellanbandet med 3 element om tre
//   strån. Elementen växer när de blir färre, så att fläcken täcker lika
//   mycket;
// - elementets yta är fläckens delad på elementen, radien r/√K, så att
//   plantorna uppifrån täcker ungefär den yta modellen säger att bladen
//   skuggar;
// - formen följer skottets styvhet, s_styv = smoothstep(0,35; 0,65; struktur),
//   och strukturen följer av höjden sedan 0344 (0,34 vid 0,2 m, 0,75 vid 1 m).
//   Ett böjligt element är strån som böjer sig utåt från basen, vidden
//   elementets radie men minst 15 % av höjden. Ett styvt element är tunna
//   stjälkar med bladen i en ojämn klump från en tiondel av höjden upp till
//   toppen, som ljuspasset lägger dem: jämnt från marken till höjden (0342).
//   Mekaniken bär bladen som last i toppen (Givnish, floran 10.11b), men det
//   är ljusets fördelning dynamiken räknar med;
// - höjden är modellens, ±10 % mellan elementen ur tonen (konvention). Betade
//   blad krymper bladen (√bladandel) men inte stjälkarna, som står kvar;
// - färgen är stillbildens: styv (52, 96, 38), böjlig (112, 150, 60), ±20 %
//   ur tonen, mot brunt (150, 130, 80) när bladandelen faller; stjälkarna mot
//   (96, 74, 50); formen mörknar mot sin bas (0,5 av ljuset längst ned),
//   konvention för självskugga.
// Ljuset är markens (sol och himmel, terrang.js) plus återkastet från marken
// på de ytor som vänder sig nedåt, med markens albedo 0,2 (konvention).
// Plantorna står på terrängens yta under sin plats. Där plantorna ritas
// bär marken inte täckningens gröna ton, eftersom plantorna själva bär den.

import * as THREE from "three";
import { COL_SPACING, METER_PER_ENHET, ROW_SPACING, periodM } from "./geometri.js";
import { TILE } from "./protokoll.js";
import { GLSL_LJUS } from "./terrang.js";

export const NARA_M = 300;        // närbandets radie, m (docs/bilden.md 9.6)
export const MELLAN_M = 1500;     // mellanbandets
const OMBE_M = 25;                // ny närcirkel när kameran flyttat så långt
const TONING_M = 60;
const TONING_MELLAN_M = 200;
const DETALJ_M = 60;              // närbandets detaljnivå: alla element inom
const DETALJ_LOD = [15, 50];      // 60 m, glesnade till 3 mellan 15 och 50 m
// Bitarnas sida per band, m: omkring 15 bitar i detaljnivån, 70 i närbandet
// och 110 i mellanbandet.
const BIT_M = { detalj: 30, nara: 75, mellan: 250 };

const lin = (c) => ((c / 255 + 0.055) / 1.055) ** 2.4;
const rgb = (a) => new THREE.Vector3(...a.map(lin));

const GLSL_FORM = /* glsl */ `
attribute vec4 iA;     // x m, mark m, z m, höjd L m
attribute vec4 iB;     // täckt radie r m, bladandel, struktur, ton
attribute float iC;    // log2 av antalet skott
attribute float aElem; // elementets nummer i plantan
attribute float aDel;  // 0 strån eller stjälkar, 1 bladen i toppen
uniform vec2 uVarld;
uniform vec3 uStyv, uBojlig, uBrun, uStam;
uniform float uK;      // element per planta i bandet
uniform vec3 uLod;     // glesningen: från, till (m) och andelen av K som faller bort
uniform float uBand;   // 0 närbandet, 1 mellanbandet
uniform float uNaraR, uToning;
varying vec3 vW;
varying vec3 vN;
varying vec3 vCol;
varying float vAo;
vec3 platsen() {
  vec2 p = iA.xz;
  p += uVarld * floor((uKamera.xz - p) / uVarld + 0.5);
  return vec3(p.x, iA.y, p.y);
}
float styvhet() { return smoothstep(0.35, 0.65, iB.z); }
vec3 bladfarg() {
  vec3 bas = mix(uBojlig, uStyv, styvhet()) * (0.8 + 0.4 * iB.w);
  return mix(uBrun, bas, iB.y);
}
const vec4 BORT = vec4(0.0, 0.0, 2.0, 1.0);   // utanför klippningen
`;

const SKOTT_VERT = /* glsl */ `
${GLSL_LJUS}
${GLSL_FORM}
void main() {
  vec3 bas = platsen();
  float d = length(bas.xz - uKamera.xz);
  // Mellanbandet ritar inte det närbandet ensamt ritar.
  if (uBand > 0.5 && d < uNaraR - uToning) { gl_Position = BORT; return; }
  float Kd = floor(uK * (1.0 - uLod.z * smoothstep(uLod.x, uLod.y, d)) + 0.5);
  float K = max(1.0, min(Kd, floor(exp2(iC) + 0.5)));
  if (aElem >= K) { gl_Position = BORT; return; }
  float st = styvhet();
  float H = max(0.02, iA.w * (0.9 + 0.2 * fract(iB.w * 31.7 + aElem * 0.618)));
  float rel = K > 1.0 ? 0.85 * sqrt((aElem + 0.5) / K) : 0.0;
  float ang = aElem * 2.39996 + iB.w * 6.2832;
  vec3 mitt = bas + vec3(iB.x * rel * cos(ang), 0.0, iB.x * rel * sin(ang));
  float re = iB.x / sqrt(K);
  float bl = sqrt(max(iB.y, 0.05));
  vec3 w;
  if (aDel < 0.5) {
    float sx = mix(max(re, 0.15 * H) * bl, 0.3 * re, st);
    w = mitt + vec3(position.x * sx, position.y * H, position.z * sx);
    vN = normalize(vec3(normal.x / sx, normal.y / H, normal.z / sx));
    vCol = mix(bladfarg(), uStam, 0.7 * st);
  } else {
    float rr = re * bl * st;
    if (rr < 1e-3) { gl_Position = BORT; return; }
    vec3 sk = vec3(rr, 0.43 * H, rr);
    w = mitt + vec3(0.0, 0.55 * H, 0.0) + position * sk;
    vN = normalize(normal / sk);
    vCol = bladfarg();
  }
  vW = w;
  vAo = mix(0.5, 1.0, clamp((w.y - bas.y) / H, 0.0, 1.0));
  gl_Position = projectionMatrix * viewMatrix * vec4(w, 1.0);
}
`;

const FRAG = /* glsl */ `
${GLSL_LJUS}
uniform float uBand;          // 0 närbandet, 1 mellanbandet
uniform float uNaraR, uToning, uMellanR, uToningMellan;
varying vec3 vW;
varying vec3 vN;
varying vec3 vCol;
varying float vAo;
void main() {
  float d = length(vW.xz - uKamera.xz);
  float brus = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  float bort = smoothstep(uNaraR - uToning, uNaraR, d);
  if (uBand < 0.5) {
    if (brus < bort) discard;
  } else {
    if (brus >= bort || brus < smoothstep(uMellanR - uToningMellan, uMellanR, d)) discard;
  }
  vec3 n = normalize(vN);
  if (!gl_FrontFacing) n = -n;      // stråna syns från båda sidor
  const float MARK_ALBEDO = 0.2;
  vec3 col = vCol * vAo * (ljusAv(n, vW) + MARK_ALBEDO * ljusAv(vec3(0.0, 1.0, 0.0), vW) * (0.5 - 0.5 * n.y));
  gl_FragColor = vec4(iLuft(col, vW), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// En plantas K element i enhetsrummet: basen i origo, höjden 1 och vidden 1.
// Varje element har B strån som går utåt längs sin riktning (gyllene vinkeln
// mellan stråna), böjer sig och smalnar till en spets, och en ojämn klump av
// blad: en ring om N hörn på radien 0,7–1 och höjden −0,25–0,25, med en spets
// uppåt (y 1) och en nedåt (y −1), 2N trianglar. Hörnen bär elementets
// nummer (`aElem`) och delen (`aDel`); skuggaren placerar, skalar och
// stänger av element och delar.
function skottGeometri(K, B, punkter, N) {
  const pos = [], nrm = [], elem = [], del = [], idx = [];
  const hörn = (x, y, z, nx, ny, nz, k, dd) => {
    pos.push(x, y, z); nrm.push(nx, ny, nz); elem.push(k); del.push(dd);
    return pos.length / 3 - 1;
  };
  for (let k = 0; k < K; k++) {
    for (let j = 0; j < B; j++) {
      const a = (j + k * B) * 2.39996, ca = Math.cos(a), sa = Math.sin(a);
      const b0 = pos.length / 3;
      for (let i = 0; i < punkter.length; i++) {
        const [rad, h, bw] = punkter[i];
        const [r0, h0] = punkter[Math.max(0, i - 1)], [r1, h1] = punkter[Math.min(punkter.length - 1, i + 1)];
        const dr = r1 - r0, dh = h1 - h0, l = Math.hypot(dr, dh) || 1;
        for (const sid of [-1, 1]) {
          hörn(rad * ca - sid * bw * sa, h, rad * sa + sid * bw * ca, -dh / l * ca, dr / l, -dh / l * sa, k, 0);
        }
      }
      for (let i = 0; i + 1 < punkter.length; i++) {
        const v = b0 + 2 * i;
        idx.push(v, v + 1, v + 2, v + 1, v + 3, v + 2);
      }
    }
    const upp = hörn(0, 1, 0, 0, 1, 0, k, 1), ned = hörn(0, -1, 0, 0, -1, 0, k, 1);
    const ring = [];
    for (let i = 0; i < N; i++) {
      const a = (i / N) * 2 * Math.PI + 1.3 * k;
      const rr = i % 2 ? 0.7 : 1.0, y = 0.5 * ((i * 7 + k * 3) % 4) / 3 - 0.25;
      ring.push(hörn(rr * Math.cos(a), y, rr * Math.sin(a), Math.cos(a), 0.2, Math.sin(a), k, 1));
    }
    for (let i = 0; i < N; i++) {
      idx.push(upp, ring[(i + 1) % N], ring[i]);
      idx.push(ned, ring[i], ring[(i + 1) % N]);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(nrm, 3));
  g.setAttribute("aElem", new THREE.Float32BufferAttribute(elem, 1));
  g.setAttribute("aDel", new THREE.Float32BufferAttribute(del, 1));
  g.setIndex(idx);
  return g;
}

// Ett band: plantorna, var och en K element, i kvadratiska bitar med sidan
// `bitM` meter. Varje bit är ett eget instansat nät med en gränssfär, så att
// three.js hoppar över bitar utanför synfältet (mätt 3 december: 21–39 % av
// plantorna ligger i synfältet) och ritar de synliga bitarna närmast först.
// Banden fylls i en gemensam lista (`reserv`, `A`, `B`, `C`), och `klar`
// fördelar den på bitarna.
class Band {
  constructor(scene, uniforms, geo, K, band, bitM, lod = [0, 1, 0]) {
    this.scene = scene;
    this.geo = geo;
    this.bitM = bitM;
    this.mat = new THREE.ShaderMaterial({
      vertexShader: SKOTT_VERT, fragmentShader: FRAG, side: THREE.DoubleSide,
      uniforms: { ...uniforms, uBand: { value: band }, uK: { value: K },
                  uLod: { value: new THREE.Vector3(...lod) } },
    });
    this.bitar = new Map();     // nyckel -> { mesh, A, B, C, kap }
    this.synligt = true;
    this.n = 0;
    this.kap = 0;
    this.reserv(16384);
  }

  reserv(n) {
    if (n <= this.kap) return;
    this.kap = Math.max(n, 2 * this.kap);
    this.A = new Float32Array(4 * this.kap);
    this.B = new Float32Array(4 * this.kap);
    this.C = new Float32Array(this.kap);
    this.nyckel = new Float64Array(this.kap);
  }

  _bit(nyckel, n) {
    let b = this.bitar.get(nyckel);
    if (b && b.kap >= n) return b;
    if (b) { this.scene.remove(b.mesh); b.mesh.geometry.dispose(); }
    const kap = Math.max(64, n, b ? 2 * b.kap : 0);
    b = { kap, A: new Float32Array(4 * kap), B: new Float32Array(4 * kap), C: new Float32Array(kap) };
    const bas = this.geo, g = new THREE.InstancedBufferGeometry();
    g.index = bas.index;
    for (const k of ["position", "normal", "aElem", "aDel"]) g.setAttribute(k, bas.getAttribute(k));
    g.setAttribute("iA", new THREE.InstancedBufferAttribute(b.A, 4).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("iB", new THREE.InstancedBufferAttribute(b.B, 4).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("iC", new THREE.InstancedBufferAttribute(b.C, 1).setUsage(THREE.DynamicDrawUsage));
    g.instanceCount = 0;
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 0);
    // Skuggaren läser inte modellmatrisen: nätets plats är bitens mitt, och
    // den används bara till gallringen och till ordningen närmast först.
    b.mesh = new THREE.Mesh(g, this.mat);
    b.mesh.visible = this.synligt;
    this.scene.add(b.mesh);
    this.bitar.set(nyckel, b);
    return b;
  }

  // De n första plantorna i listan fördelas på bitarna. Platserna läggs i den
  // kopia av torusen som ligger närmast `k` (skuggaren gör samma sak per bild).
  klar(n, k = null, pw = 0, ph = 0) {
    this.n = n;
    const A = this.A, B = this.B, C = this.C, ny = this.nyckel, s = this.bitM;
    const antal = new Map();
    for (let i = 0; i < n; i++) {
      if (k) {
        A[4 * i] += pw * Math.round((k.x - A[4 * i]) / pw);
        A[4 * i + 2] += ph * Math.round((k.z - A[4 * i + 2]) / ph);
      }
      const key = (Math.floor(A[4 * i] / s) + 32768) * 65536 + Math.floor(A[4 * i + 2] / s) + 32768;
      ny[i] = key;
      antal.set(key, (antal.get(key) || 0) + 1);
    }
    const fyllt = new Map();
    for (const [key, m] of antal) {
      const b = this._bit(key, m);
      fyllt.set(key, { b, j: 0, x0: Infinity, x1: -Infinity, z0: Infinity, z1: -Infinity,
                       y0: Infinity, y1: -Infinity, r: 0 });
    }
    for (let i = 0; i < n; i++) {
      const f = fyllt.get(ny[i]), b = f.b, j = f.j++;
      for (let c = 0; c < 4; c++) { b.A[4 * j + c] = A[4 * i + c]; b.B[4 * j + c] = B[4 * i + c]; }
      b.C[j] = C[i];
      const x = A[4 * i], y = A[4 * i + 1], z = A[4 * i + 2];
      if (x < f.x0) f.x0 = x; if (x > f.x1) f.x1 = x;
      if (z < f.z0) f.z0 = z; if (z > f.z1) f.z1 = z;
      if (y < f.y0) f.y0 = y;
      if (y + 1.1 * A[4 * i + 3] > f.y1) f.y1 = y + 1.1 * A[4 * i + 3];
      if (B[4 * i] > f.r) f.r = B[4 * i];
    }
    for (const [key, b] of this.bitar) {
      const f = fyllt.get(key), g = b.mesh.geometry;
      if (!f) { g.instanceCount = 0; b.mesh.visible = false; continue; }
      for (const a of ["iA", "iB", "iC"]) g.getAttribute(a).needsUpdate = true;
      g.instanceCount = f.j;
      b.mesh.visible = this.synligt;
      b.mesh.position.set(0.5 * (f.x0 + f.x1), 0.5 * (f.y0 + f.y1), 0.5 * (f.z0 + f.z1));
      g.boundingSphere.radius = 0.5 * Math.hypot(f.x1 - f.x0 + 2 * f.r, f.y1 - f.y0, f.z1 - f.z0 + 2 * f.r);
    }
  }

  synlig(v) {
    this.synligt = v;
    for (const b of this.bitar.values()) b.mesh.visible = v && b.mesh.geometry.instanceCount > 0;
  }

  // Alla bitars nät, för mätningar.
  get nat() { return [...this.bitar.values()].map((b) => b.mesh); }
}

export class Flora {
  constructor(scene, atm, kamera) {
    this.scene = scene;
    this.kamera = kamera;
    this.ground = () => 0;
    this.terrang = null;
    this.varld = null;
    this.mitt = null;           // senaste närcirkelns centrum, m
    this.rutor = new Map();     // mellanbandet: ruta -> Float32Array(9 n)
    this.rutnyckel = "";
    this.rutT = 0;
    this.smutsig = false;
    this.ko = [];               // plantblock som väntar på att packas upp
    this.antal = 0;             // plantor i närbandet
    this.antalMellan = 0;
    const u = {
      ...atm.uniforms,
      uKamera: { value: kamera.pos },
      uVarld: { value: new THREE.Vector2(1, 1) },
      uStyv: { value: rgb([52, 96, 38]) },
      uBojlig: { value: rgb([112, 150, 60]) },
      uBrun: { value: rgb([150, 130, 80]) },
      uStam: { value: rgb([96, 74, 50]) },   // stjälkarna
      uNaraR: { value: NARA_M },
      uToning: { value: TONING_M },
      uMellanR: { value: MELLAN_M },
      uToningMellan: { value: TONING_MELLAN_M },
    };
    this.uniforms = u;
    // Närbandet i två nivåer, delade efter avståndet när bildrutan kommer.
    this.detalj = new Band(scene, u,
      skottGeometri(8, 5, [[0.08, 0, 0.10], [0.5, 0.78, 0.07], [1.0, 1.0, 0.0]], 8), 8, 0,
      BIT_M.detalj, [DETALJ_LOD[0], DETALJ_LOD[1], 5 / 8]);
    const enkel = () => skottGeometri(3, 3, [[0.08, 0, 0.14], [0.9, 1.0, 0.0]], 6);
    this.nara = new Band(scene, u, enkel(), 3, 0, BIT_M.nara);
    this.mellan = new Band(scene, u, enkel(), 3, 1, BIT_M.mellan);
    this.mellanMitt = null;     // kameran när mellanbandet senast fördelades
  }

  setVarld(varld, terrang) {
    const [wM, hM] = periodM(varld);
    this.uniforms.uVarld.value.set(wM, hM);
    this.varld = varld;
    this.terrang = terrang;
    this.ground = terrang ? (x, z) => terrang.hojdM(x, z) : () => 0;
    this.mitt = null;
    this.rutor.clear();
    this.ko = [];
    this.rutnyckel = "";
    this.mellanMitt = null;
    this.detalj.klar(0);
    this.nara.klar(0);
    this.mellan.klar(0);
    this.antal = this.antalMellan = 0;
  }

  // Be om närcirkeln när kameran flyttat sig, och om mellanbandets rutor när
  // mängden rutor inom räckhåll ändrats; `nu` tvingar fram båda.
  begar(conn, nu = false) {
    const k = this.kamera.pos;
    if (nu || !this.mitt || Math.hypot(k.x - this.mitt[0], k.z - this.mitt[1]) >= OMBE_M) {
      this.mitt = [k.x, k.z];
      conn.send({ cmd: "nara", x: k.x / METER_PER_ENHET, y: k.z / METER_PER_ENHET,
                  r: (NARA_M + OMBE_M) / METER_PER_ENHET });
    }
    if (this.terrang) this.terrang.uNara.value.set(k.x, k.z, MELLAN_M, TONING_MELLAN_M);
    const t = performance.now();
    if (!this.varld || (!nu && t - this.rutT < 500)) return;
    this.rutT = t;
    const v = this.varld, [wM, hM] = periodM(v);
    const rutaX = TILE * COL_SPACING * METER_PER_ENHET, rutaZ = TILE * ROW_SPACING * METER_PER_ENHET;
    const rects = [];
    for (let ty = 0; ty < v.nty; ty++) for (let tx = 0; tx < v.ntx; tx++) {
      let dx = Math.abs((tx + 0.5) * rutaX - k.x) % wM, dz = Math.abs((ty + 0.5) * rutaZ - k.z) % hM;
      dx = Math.min(dx, wM - dx); dz = Math.min(dz, hM - dz);
      if (Math.hypot(dx, dz) - 0.71 * Math.hypot(rutaX, rutaZ) < MELLAN_M) rects.push([tx, ty, tx + 1, ty + 1]);
    }
    const nyckel = JSON.stringify(rects);
    if (nu || nyckel !== this.rutnyckel) {
      this.rutnyckel = nyckel;
      this.vill = new Set(rects.map(([tx, ty]) => ty * v.ntx + tx));
      for (const tid of [...this.rutor.keys()]) if (!this.vill.has(tid)) this.rutor.delete(tid);
      this.smutsig = true;
      conn.send({ cmd: "plantrutor", rects });
    }
  }

  // Bildrutans närband blir instanser, inom 60 m i detaljnivån.
  ruta(m) {
    const a = m.arrays, id = a.flora_nara_id;
    const n = id ? id.length : 0;
    const X = a.flora_nara_x, Y = a.flora_nara_y, L = a.flora_nara_hojd, R = a.flora_nara_krona;
    const BL = a.flora_nara_blad, S = a.flora_nara_struktur, T = a.flora_nara_ton;
    const SK = a.flora_nara_skott;
    const k = this.kamera.pos, [pw, ph] = [this.uniforms.uVarld.value.x, this.uniforms.uVarld.value.y];
    const D = this.detalj, N = this.nara;
    D.reserv(n);
    N.reserv(n);
    let nd = 0, nn = 0;
    for (let i = 0; i < n; i++) {
      const x = X[i] * METER_PER_ENHET, z = Y[i] * METER_PER_ENHET;
      let dx = Math.abs(x - k.x) % pw, dz = Math.abs(z - k.z) % ph;
      dx = Math.min(dx, pw - dx); dz = Math.min(dz, ph - dz);
      const B0 = dx * dx + dz * dz < DETALJ_M * DETALJ_M ? D : N;
      const j = B0 === D ? nd++ : nn++;
      B0.A[4 * j] = x;
      B0.A[4 * j + 1] = this.ground(x, z);
      B0.A[4 * j + 2] = z;
      B0.A[4 * j + 3] = L[i];
      B0.B[4 * j] = R[i];
      B0.B[4 * j + 1] = BL[i] / 255;
      B0.B[4 * j + 2] = S[i] / 255;
      B0.B[4 * j + 3] = T[i] / 255;
      B0.C[j] = SK ? SK[i] / 255 * 16 : 0;
    }
    D.klar(nd, k, pw, ph);
    N.klar(nn, k, pw, ph);
    this.antal = n;
    this.antalDetalj = nd;
  }

  // Mellanbandets rutor ur ett rutmeddelande: till kön.
  plantrutor(blocks) {
    for (const b of blocks) if (b.g === "plantor") this.ko.push(b);
  }

  _packaUpp(b) {
    {
      if (this.vill && !this.vill.has(b.tid)) return;
      const f = b.fields, n = b.n;
      const deq = (name, i) => {
        const { raw, q } = f[name];
        return raw[i] / (raw.BYTES_PER_ELEMENT === 1 ? 255 : 65535) * (q[1] - q[0]) + q[0];
      };
      const x0 = b.c0 * COL_SPACING, y0 = b.r0 * ROW_SPACING;
      const d = new Float32Array(9 * n);
      for (let i = 0; i < n; i++) {
        const x = (x0 + deq("x", i)) * METER_PER_ENHET, z = (y0 + deq("y", i)) * METER_PER_ENHET;
        d[9 * i] = x;
        d[9 * i + 1] = this.ground(x, z);
        d[9 * i + 2] = z;
        d[9 * i + 3] = deq("hojd", i);
        d[9 * i + 4] = deq("krona", i);
        d[9 * i + 5] = deq("blad", i);
        d[9 * i + 6] = deq("struktur", i);
        d[9 * i + 7] = deq("ton", i);
        d[9 * i + 8] = deq("skott", i);
      }
      this.rutor.set(b.tid, d);
      this.smutsig = true;
    }
  }

  // Kön packas upp inom tidsbudgeten, och mellanbandets instanser byggs om
  // när den är tom och en ruta kommit eller fallit bort, eller när kameran
  // flyttat sig 400 m (torusens kopia av en planta kan då ha bytts).
  update() {
    const t0 = performance.now();
    while (this.ko.length && performance.now() - t0 < 4) this._packaUpp(this.ko.shift());
    const k = this.kamera.pos, mm = this.mellanMitt;
    if (mm && Math.hypot(k.x - mm[0], k.z - mm[1]) > 400) this.smutsig = true;
    if (this.ko.length || !this.smutsig) return;
    this.smutsig = false;
    let n = 0;
    for (const d of this.rutor.values()) n += d.length / 9;
    const M = this.mellan;
    M.reserv(n);
    let o = 0;
    for (const d of this.rutor.values()) {
      for (let i = 0; i < d.length; i += 9) {
        M.A[o] = d[i]; M.A[o + 1] = d[i + 1]; M.A[o + 2] = d[i + 2]; M.A[o + 3] = d[i + 3];
        M.B[o] = d[i + 4]; M.B[o + 1] = d[i + 5]; M.B[o + 2] = d[i + 6]; M.B[o + 3] = d[i + 7];
        M.C[o / 4] = d[i + 8];
        o += 4;
      }
    }
    const u = this.uniforms.uVarld.value;
    M.klar(n, k, u.x, u.y);
    this.mellanMitt = [k.x, k.z];
    this.antalMellan = n;
  }
}
