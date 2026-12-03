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
// Formbiblioteket är en konvention, och formen väljs ur talen:
// - styvheten s_styv = smoothstep(0,35; 0,65; struktur). En planta ritas som
//   krona med sannolikheten s_styv och annars som tuva, valt ur tonen, så att
//   samma planta alltid får samma form och andelen kronor följer styvheten;
// - kronan är en ellipsoid med kronradien som vågrät halvaxel. En styv krona
//   krymper i bredd när bladen dras in (√bladandel), som i stillbilden. Vid
//   hög struktur och höjd lyfts kronans bas till 45 % av höjden,
//   smoothstep(0,5; 0,85; struktur) · smoothstep(1; 3; L m), och en stam syns
//   under den;
// - tuvan är strån som böjer sig utåt från basen, höjden L · (0,35 + 0,65 ·
//   bladandel) och vidden kronradien, minst en tiondel av höjden;
// - färgen är stillbildens: styv (52, 96, 38), böjlig (112, 150, 60), ±20 %
//   ur tonen, mot brunt (150, 130, 80) när bladandelen faller; formen mörknar
//   mot sin bas (0,55 av ljuset längst ned), konvention för självskugga.
// Ljuset är markens (sol och himmel, terrang.js) plus återkastet från marken
// på de ytor som vänder sig nedåt, med markens albedo 0,2 (konvention).
// Plantorna står på terrängens yta under sin plats. Där plantorna ritas
// bär marken inte täckningens gröna ton, eftersom plantorna själva bär den.

import * as THREE from "three";
import { COL_SPACING, METER_PER_ENHET, ROW_SPACING, extentM } from "./geometri.js";
import { TILE } from "./protokoll.js";
import { GLSL_LJUS } from "./terrang.js";

export const NARA_M = 300;        // närbandets radie, m (docs/bilden.md 9.6)
export const MELLAN_M = 1500;     // mellanbandets
const OMBE_M = 25;                // ny närcirkel när kameran flyttat så långt
const TONING_M = 60;
const TONING_MELLAN_M = 200;

const lin = (c) => ((c / 255 + 0.055) / 1.055) ** 2.4;
const rgb = (a) => new THREE.Vector3(...a.map(lin));

const GLSL_FORM = /* glsl */ `
attribute vec4 iA;   // x m, mark m, z m, höjd L m
attribute vec4 iB;   // kronradie m, bladandel, struktur, ton
uniform vec2 uVarld;
uniform vec3 uStyv, uBojlig, uBrun;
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
bool arKrona() { return fract(iB.w * 97.31 + 0.17) < styvhet(); }
float kronbas() { return 0.45 * iA.w * smoothstep(0.5, 0.85, iB.z) * smoothstep(1.0, 3.0, iA.w); }
float kronTopp() { return iA.w * mix(0.35 + 0.65 * iB.y, 1.0, styvhet()); }
vec3 bladfarg() {
  vec3 bas = mix(uBojlig, uStyv, styvhet()) * (0.8 + 0.4 * iB.w);
  return mix(uBrun, bas, iB.y);
}
const vec4 BORT = vec4(0.0, 0.0, 2.0, 1.0);   // utanför klippningen
`;

const KRONA_VERT = /* glsl */ `
${GLSL_LJUS}
${GLSL_FORM}
void main() {
  if (!arKrona()) { gl_Position = BORT; return; }
  vec3 bas = platsen();
  float hb = kronbas(), top = max(hb + 0.05, kronTopp());
  float bredd = max(0.03, iB.x * mix(1.0, sqrt(iB.y), styvhet()) * (0.85 + 0.3 * fract(iB.w * 7.13)));
  float ay = 0.5 * (top - hb);
  vec3 ax = vec3(bredd, ay, bredd);
  vec3 w = bas + vec3(0.0, hb + ay, 0.0) + position * ax;
  vW = w;
  vN = normalize(position / ax);
  vCol = bladfarg();
  vAo = mix(0.55, 1.0, 0.5 + 0.5 * position.y);
  gl_Position = projectionMatrix * viewMatrix * vec4(w, 1.0);
}
`;

const STAM_VERT = /* glsl */ `
${GLSL_LJUS}
${GLSL_FORM}
uniform vec3 uStam;
void main() {
  float hb = kronbas();
  if (!arKrona() || hb <= 0.0) { gl_Position = BORT; return; }
  vec3 bas = platsen();
  float h = hb + 0.5 * (kronTopp() - hb);
  float rs = 0.02 + 0.012 * iA.w;
  vec3 w = bas + vec3(position.x * rs, position.y * h, position.z * rs);
  vW = w;
  vN = normalize(vec3(position.x, 0.0, position.z));
  vCol = uStam;
  vAo = 0.8;
  gl_Position = projectionMatrix * viewMatrix * vec4(w, 1.0);
}
`;

const TUVA_VERT = /* glsl */ `
${GLSL_LJUS}
${GLSL_FORM}
void main() {
  if (arKrona()) { gl_Position = BORT; return; }
  vec3 bas = platsen();
  float ht = max(0.05, iA.w * (0.35 + 0.65 * iB.y));
  float rt = max(iB.x, 0.1 * ht);
  vec3 s = vec3(rt, ht, rt);
  vec3 w = bas + position * s;
  vW = w;
  vN = normalize(normal / s);
  vCol = bladfarg();
  vAo = mix(0.5, 1.0, position.y);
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
  if (!gl_FrontFacing) n = -n;      // tuvans strån syns från båda sidor
  const float MARK_ALBEDO = 0.2;
  vec3 col = vCol * vAo * (ljusAv(n, vW) + MARK_ALBEDO * ljusAv(vec3(0.0, 1.0, 0.0), vW) * (0.5 - 0.5 * n.y));
  gl_FragColor = vec4(iLuft(col, vW), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// Tuvans strån i enhetsrummet: basen i origo, höjden 1 och vidden 1. Varje
// strå går utåt längs sin riktning (gyllene vinkeln mellan stråna), böjer
// sig och smalnar till en spets. Normalen ligger i stråets lodplan.
function tuvaGeometri(K, punkter) {
  const pos = [], nrm = [], idx = [];
  for (let j = 0; j < K; j++) {
    const a = j * 2.39996, ca = Math.cos(a), sa = Math.sin(a);
    const b0 = pos.length / 3;
    for (let i = 0; i < punkter.length; i++) {
      const [rad, h, bw] = punkter[i];
      const [r0, h0] = punkter[Math.max(0, i - 1)], [r1, h1] = punkter[Math.min(punkter.length - 1, i + 1)];
      const dr = r1 - r0, dh = h1 - h0, l = Math.hypot(dr, dh) || 1;
      const nx = -dh / l * ca, ny = dr / l, nz = -dh / l * sa;
      for (const sid of [-1, 1]) {
        pos.push(rad * ca - sid * bw * sa, h, rad * sa + sid * bw * ca);
        nrm.push(nx, ny, nz);
      }
    }
    for (let i = 0; i + 1 < punkter.length; i++) {
      const v = b0 + 2 * i;
      idx.push(v, v + 1, v + 2, v + 1, v + 3, v + 2);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(nrm, 3));
  g.setIndex(idx);
  return g;
}

function stamGeometri(sidor) {
  const g = new THREE.CylinderGeometry(1, 1, 1, sidor, 1, true);
  g.translate(0, 0.5, 0);
  return g;
}

// Ett band: tre instansade nät (krona, stam, tuva) som delar sina attribut.
class Band {
  constructor(scene, uniforms, geo, band) {
    this.scene = scene;
    this.geo = geo;
    const u = { ...uniforms, uBand: { value: band } };
    this.mat = {
      krona: new THREE.ShaderMaterial({ vertexShader: KRONA_VERT, fragmentShader: FRAG, uniforms: u }),
      stam: new THREE.ShaderMaterial({ vertexShader: STAM_VERT, fragmentShader: FRAG, uniforms: u }),
      tuva: new THREE.ShaderMaterial({ vertexShader: TUVA_VERT, fragmentShader: FRAG, uniforms: u,
                                       side: THREE.DoubleSide }),
    };
    this.mesh = {};
    this.n = 0;
    this._kapacitet(16384);
  }

  _kapacitet(n) {
    for (const m of Object.values(this.mesh)) { this.scene.remove(m); m.geometry.dispose(); }
    this.kap = n;
    this.A = new Float32Array(4 * n);
    this.B = new Float32Array(4 * n);
    const iA = new THREE.InstancedBufferAttribute(this.A, 4).setUsage(THREE.DynamicDrawUsage);
    const iB = new THREE.InstancedBufferAttribute(this.B, 4).setUsage(THREE.DynamicDrawUsage);
    for (const k of Object.keys(this.geo)) {
      const bas = this.geo[k], g = new THREE.InstancedBufferGeometry();
      g.index = bas.index;
      g.setAttribute("position", bas.getAttribute("position"));
      if (bas.getAttribute("normal")) g.setAttribute("normal", bas.getAttribute("normal"));
      g.setAttribute("iA", iA);
      g.setAttribute("iB", iB);
      g.instanceCount = 0;
      const m = new THREE.Mesh(g, this.mat[k]);
      m.frustumCulled = false;
      this.scene.add(m);
      this.mesh[k] = m;
    }
  }

  reserv(n) { if (n > this.kap) this._kapacitet(Math.max(n, 2 * this.kap)); }

  klar(n) {
    this.n = n;
    for (const m of Object.values(this.mesh)) {
      const g = m.geometry;
      g.getAttribute("iA").needsUpdate = true;
      g.getAttribute("iB").needsUpdate = true;
      g.instanceCount = n;
    }
  }

  synlig(v) { for (const m of Object.values(this.mesh)) m.visible = v; }
}

export class Flora {
  constructor(scene, atm, kamera) {
    this.scene = scene;
    this.kamera = kamera;
    this.ground = () => 0;
    this.terrang = null;
    this.varld = null;
    this.mitt = null;           // senaste närcirkelns centrum, m
    this.rutor = new Map();     // mellanbandet: ruta -> Float32Array(8 n)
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
      uStam: { value: rgb([96, 74, 50]) },
      uNaraR: { value: NARA_M },
      uToning: { value: TONING_M },
      uMellanR: { value: MELLAN_M },
      uToningMellan: { value: TONING_MELLAN_M },
    };
    this.uniforms = u;
    this.nara = new Band(scene, u, {
      krona: new THREE.IcosahedronGeometry(1, 1),
      stam: stamGeometri(5),
      tuva: tuvaGeometri(7, [[0.08, 0, 0.10], [0.5, 0.78, 0.07], [1.0, 1.0, 0.0]]),
    }, 0);
    this.mellan = new Band(scene, u, {
      krona: new THREE.IcosahedronGeometry(1, 0),
      tuva: tuvaGeometri(3, [[0.08, 0, 0.14], [0.9, 1.0, 0.0]]),
    }, 1);
  }

  setVarld(varld, terrang) {
    const [wM, hM] = extentM(varld.width, varld.height);
    this.uniforms.uVarld.value.set(wM, hM);
    this.varld = varld;
    this.terrang = terrang;
    this.ground = terrang ? (x, z) => terrang.hojdM(x, z) : () => 0;
    this.mitt = null;
    this.rutor.clear();
    this.ko = [];
    this.rutnyckel = "";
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
    const v = this.varld, [wM, hM] = extentM(v.width, v.height);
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

  // Bildrutans närband blir instanser.
  ruta(m) {
    const a = m.arrays, id = a.flora_nara_id;
    const n = id ? id.length : 0;
    const B0 = this.nara;
    B0.reserv(n);
    const X = a.flora_nara_x, Y = a.flora_nara_y, L = a.flora_nara_hojd, R = a.flora_nara_krona;
    const BL = a.flora_nara_blad, S = a.flora_nara_struktur, T = a.flora_nara_ton;
    const A = B0.A, B = B0.B;
    for (let i = 0; i < n; i++) {
      const x = X[i] * METER_PER_ENHET, z = Y[i] * METER_PER_ENHET;
      A[4 * i] = x;
      A[4 * i + 1] = this.ground(x, z);
      A[4 * i + 2] = z;
      A[4 * i + 3] = L[i];
      B[4 * i] = R[i];
      B[4 * i + 1] = BL[i] / 255;
      B[4 * i + 2] = S[i] / 255;
      B[4 * i + 3] = T[i] / 255;
    }
    B0.klar(n);
    this.antal = n;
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
      const d = new Float32Array(8 * n);
      for (let i = 0; i < n; i++) {
        const x = (x0 + deq("x", i)) * METER_PER_ENHET, z = (y0 + deq("y", i)) * METER_PER_ENHET;
        d[8 * i] = x;
        d[8 * i + 1] = this.ground(x, z);
        d[8 * i + 2] = z;
        d[8 * i + 3] = deq("hojd", i);
        d[8 * i + 4] = deq("krona", i);
        d[8 * i + 5] = deq("blad", i);
        d[8 * i + 6] = deq("struktur", i);
        d[8 * i + 7] = deq("ton", i);
      }
      this.rutor.set(b.tid, d);
      this.smutsig = true;
    }
  }

  // Kön packas upp inom tidsbudgeten, och mellanbandets instanser byggs om
  // när den är tom och en ruta kommit eller fallit bort.
  update() {
    const t0 = performance.now();
    while (this.ko.length && performance.now() - t0 < 4) this._packaUpp(this.ko.shift());
    if (this.ko.length || !this.smutsig) return;
    this.smutsig = false;
    let n = 0;
    for (const d of this.rutor.values()) n += d.length / 8;
    const M = this.mellan;
    M.reserv(n);
    let o = 0;
    for (const d of this.rutor.values()) {
      for (let i = 0; i < d.length; i += 8) {
        M.A[o] = d[i]; M.A[o + 1] = d[i + 1]; M.A[o + 2] = d[i + 2]; M.A[o + 3] = d[i + 3];
        M.B[o] = d[i + 4]; M.B[o + 1] = d[i + 5]; M.B[o + 2] = d[i + 6]; M.B[o + 3] = d[i + 7];
        o += 4;
      }
    }
    M.klar(n);
    this.antalMellan = n;
  }
}
