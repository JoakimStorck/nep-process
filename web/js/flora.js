// flora.js — närbandets plantor (docs/bilden.md 9.6, P9 C1).
//
// Servern skickar varje planta i en cirkel kring kameran (protokoll 16):
// organism-id, plats, höjd L och kronradie r i meter (`vaxtgeometri`),
// bladandel och struktur. Sidan ber om cirkeln med `nara` när kameran flyttat
// sig en bit, och ritar varje planta som en instans.
//
// Formbiblioteket är en konvention, och formen väljs steglöst ur talen:
// - kronan är en ellipsoid med kronradien som vågrät halvaxel;
// - styvheten s_styv = smoothstep(0,35; 0,65; struktur) går från tuva till
//   buske: en böjlig planta krymper i höjd när bladen dras in
//   (0,35 + 0,65 · bladandel), en styv i bredd (√bladandel), som stillbilden;
// - stammen: vid hög struktur och höjd lyfts kronans bas till 45 % av höjden,
//   stam = smoothstep(0,5; 0,85; struktur) · smoothstep(1; 3; L m), och en stam
//   syns under den;
// - färgen är stillbildens: styv (52, 96, 38), böjlig (112, 150, 60), ±20 %
//   per planta ur id, mot brunt (150, 130, 80) när bladandelen faller; kronan
//   mörknar mot sin bas (0,55 av ljuset längst ned), konvention för självskugga.
// Ljuset är markens (sol och himmel, terrang.js) plus återkastet från marken
// på de ytor som vänder sig nedåt, med markens albedo 0,2 (konvention). Utan
// det var kronornas undersidor helt svarta.
// Plantorna står på terrängens yta under sin plats. Närbandets kant tonas ut
// med dithering över de sista 60 m, och inom bandet ritar marken inte
// täckningens gröna ton, eftersom plantorna själva bär den där.

import * as THREE from "three";
import { METER_PER_ENHET, extentM } from "./geometri.js";
import { GLSL_LJUS } from "./terrang.js";

export const NARA_M = 300;        // närbandets radie, m (docs/bilden.md 9.6)
const OMBE_M = 25;                // ny cirkel när kameran flyttat så långt
const TONING_M = 60;

const lin = (c) => ((c / 255 + 0.055) / 1.055) ** 2.4;
const rgb = (a) => new THREE.Vector3(...a.map(lin));

const GLSL_FORM = /* glsl */ `
attribute vec4 iA;   // x m, mark m, z m, höjd L m
attribute vec4 iB;   // kronradie m, bladandel, struktur, hash
uniform vec2 uVarld;
uniform vec3 uStyv, uBojlig, uBrun;
varying vec3 vW;
varying vec3 vN;
varying vec3 vCol;
vec3 platsen() {
  vec2 p = iA.xz;
  p += uVarld * floor((uKamera.xz - p) / uVarld + 0.5);
  return vec3(p.x, iA.y, p.y);
}
float styvhet() { return smoothstep(0.35, 0.65, iB.z); }
float kronbas() { return 0.45 * iA.w * smoothstep(0.5, 0.85, iB.z) * smoothstep(1.0, 3.0, iA.w); }
float kronTopp() { return iA.w * mix(0.35 + 0.65 * iB.y, 1.0, styvhet()); }
vec3 bladfarg() {
  vec3 bas = mix(uBojlig, uStyv, styvhet()) * (0.8 + 0.4 * iB.w);
  return mix(uBrun, bas, iB.y);
}
`;

const KRONA_VERT = /* glsl */ `
${GLSL_LJUS}
${GLSL_FORM}
varying float vAo;
void main() {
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
varying float vAo;
void main() {
  vec3 bas = platsen();
  float hb = kronbas();
  float h = hb > 0.0 ? hb + 0.5 * (kronTopp() - hb) : 0.0;
  float rs = 0.02 + 0.012 * iA.w;
  vec3 w = bas + vec3(position.x * rs, position.y * h, position.z * rs);
  vW = w;
  vN = normalize(vec3(position.x, 0.0, position.z));
  vCol = uStam;
  vAo = 0.8;
  gl_Position = projectionMatrix * viewMatrix * vec4(w, 1.0);
}
`;

const FRAG = /* glsl */ `
${GLSL_LJUS}
uniform float uNaraR, uToning;
varying vec3 vW;
varying vec3 vN;
varying vec3 vCol;
varying float vAo;
void main() {
  float d = length(vW.xz - uKamera.xz);
  float bort = smoothstep(uNaraR - uToning, uNaraR, d);
  float brus = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  if (brus < bort) discard;
  vec3 n = normalize(vN);
  const float MARK_ALBEDO = 0.2;
  vec3 col = vCol * vAo * (ljusAv(n, vW) + MARK_ALBEDO * ljusAv(vec3(0.0, 1.0, 0.0), vW) * (0.5 - 0.5 * n.y));
  gl_FragColor = vec4(iLuft(col, vW), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// Ett tal i [0, 1) per id, för färgens spridning (konvention; stillbildens
// splitmix64 med salt 3 kräver 64-bitars heltal, och tonen behöver inte vara
// densamma, bara stabil).
function hashId(id) {
  let h = Math.imul((id >>> 0) ^ 0x9e3779b9, 0x85ebca6b);
  h ^= Math.floor(id / 4294967296);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

export class Flora {
  constructor(scene, atm, kamera) {
    this.scene = scene;
    this.kamera = kamera;
    this.n = 0;
    this.kap = 0;
    this.ground = () => 0;
    this.terrang = null;
    this.mitt = null;           // senaste begärda cirkelns centrum, m
    this.antal = 0;
    const gemensamma = {
      ...atm.uniforms,
      uKamera: { value: kamera.pos },
      uVarld: { value: new THREE.Vector2(1, 1) },
      uStyv: { value: rgb([52, 96, 38]) },
      uBojlig: { value: rgb([112, 150, 60]) },
      uBrun: { value: rgb([150, 130, 80]) },
      uStam: { value: rgb([96, 74, 50]) },
      uNaraR: { value: NARA_M },
      uToning: { value: TONING_M },
    };
    this.uniforms = gemensamma;
    this.kronaBas = new THREE.IcosahedronGeometry(1, 1);
    const stam = new THREE.CylinderGeometry(1, 1, 1, 5, 1, true);
    stam.translate(0, 0.5, 0);
    this.stamBas = stam;
    this.kronaMat = new THREE.ShaderMaterial({ vertexShader: KRONA_VERT, fragmentShader: FRAG, uniforms: gemensamma });
    this.stamMat = new THREE.ShaderMaterial({ vertexShader: STAM_VERT, fragmentShader: FRAG, uniforms: gemensamma });
    this.krona = null;
    this.stam = null;
    this._kapacitet(16384);
  }

  _geo(bas) {
    const g = new THREE.InstancedBufferGeometry();
    g.index = bas.index;
    g.setAttribute("position", bas.getAttribute("position"));
    g.setAttribute("iA", new THREE.InstancedBufferAttribute(this.A, 4).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("iB", new THREE.InstancedBufferAttribute(this.B, 4).setUsage(THREE.DynamicDrawUsage));
    g.instanceCount = 0;
    return g;
  }

  _kapacitet(n) {
    if (this.krona) {
      this.scene.remove(this.krona, this.stam);
      this.krona.geometry.dispose();
      this.stam.geometry.dispose();
    }
    this.kap = n;
    this.A = new Float32Array(4 * n);
    this.B = new Float32Array(4 * n);
    this.krona = new THREE.Mesh(this._geo(this.kronaBas), this.kronaMat);
    this.stam = new THREE.Mesh(this._geo(this.stamBas), this.stamMat);
    for (const m of [this.krona, this.stam]) {
      m.frustumCulled = false;
      this.scene.add(m);
    }
  }

  setVarld(width, height, terrang) {
    const [wM, hM] = extentM(width, height);
    this.uniforms.uVarld.value.set(wM, hM);
    this.terrang = terrang;
    this.ground = terrang ? (x, z) => terrang.hojdM(x, z) : () => 0;
    this.mitt = null;
    this.n = 0;
    this.krona.geometry.instanceCount = this.stam.geometry.instanceCount = 0;
  }

  // Be om en ny cirkel när kameran flyttat sig; `nu` tvingar fram en.
  begar(conn, nu = false) {
    const k = this.kamera.pos;
    if (!nu && this.mitt && Math.hypot(k.x - this.mitt[0], k.z - this.mitt[1]) < OMBE_M) return;
    this.mitt = [k.x, k.z];
    conn.send({ cmd: "nara", x: k.x / METER_PER_ENHET, y: k.z / METER_PER_ENHET,
                r: (NARA_M + OMBE_M) / METER_PER_ENHET });
    if (this.terrang) this.terrang.uNara.value.set(k.x, k.z, NARA_M);
  }

  // Bildrutans plantrader blir instanser.
  ruta(m) {
    const a = m.arrays, id = a.flora_nara_id;
    const n = id ? id.length : 0;
    if (n > this.kap) this._kapacitet(Math.max(n, 2 * this.kap));
    const X = a.flora_nara_x, Y = a.flora_nara_y, L = a.flora_nara_hojd, R = a.flora_nara_krona;
    const BL = a.flora_nara_blad, S = a.flora_nara_struktur;
    const A = this.A, B = this.B;
    for (let i = 0; i < n; i++) {
      const x = X[i] * METER_PER_ENHET, z = Y[i] * METER_PER_ENHET;
      A[4 * i] = x;
      A[4 * i + 1] = this.ground(x, z);
      A[4 * i + 2] = z;
      A[4 * i + 3] = L[i];
      B[4 * i] = R[i];
      B[4 * i + 1] = BL[i] / 255;
      B[4 * i + 2] = S[i] / 255;
      B[4 * i + 3] = hashId(Number(id[i]));
    }
    for (const mesh of [this.krona, this.stam]) {
      const g = mesh.geometry;
      g.getAttribute("iA").needsUpdate = true;
      g.getAttribute("iB").needsUpdate = true;
      g.instanceCount = n;
    }
    this.n = this.antal = n;
  }
}
