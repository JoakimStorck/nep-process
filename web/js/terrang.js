// terrang.js — terrängen: höjdkartan som textur och ett nät kring kameran
// (docs/bilden.md 11, P9 B2).
//
// Höjden. Cellernas höjd ligger i en flyttalstextur, en texel per cell, i
// meter. Ytan mellan cellcentrum är en konvention: Catmull-Rom längs varje
// rad, i radens egen kolumnkoordinat (udda rader är förskjutna en halv
// kolumn), och sedan Catmull-Rom mellan fyra rader. Den går genom varje
// cells höjd och har kontinuerlig lutning, så hexfacetterna försvinner.
// Samma funktion finns i JavaScript (`hojdM`) för kameran som går på marken.
//
// Nätet. Nio nivåer, var och en ett rutnät om N × N rutor med steget
// 2 m · 2^L, centrerat på kameran och fäst vid nivåns dubbla steg. Nära sin
// yttre kant glider varannan hörnpunkt in på nästa nivås gitter
// (geomorfning), så att kanten blir exakt nästa nivås kant. Inom nästa finare
// nivås område, utom ett steg närmast dess kant, trycks den grövre nivåns hörn
// långt ned, så att dess trianglar där ligger under den finare ytan. I bandet
// vid kanten finns båda ytorna, och den grövre ligger en aning bakom i
// djupled. (Att i stället kasta den grövre nivåns pixlar efter var strålen
// träffar gav hål i flyktiga vinklar: strålen passerade under den grövre ytan
// där den finare låg lägre, prövat i 0307.) Antalet hörn är detsamma
// oavsett världens storlek. Positionen tas modulo världen i texturuppslaget,
// så torusen kommer av sig själv.
//
// Markens färg är en konvention tills kronskiktet (C3) och plantorna (C1)
// finns: bar jord mörknar med markfukten, förnan drar mot brunt och
// täckningen (anspråket) mot grönt. Ljuset är solen ur bildrutan (A7) med en
// tid på dygnet som konvention, genom atmosfären (atmosfar.js, B4): solens
// direkta ljus dämpat längs vägen genom luften, himlens ljus över ytan och
// luftperspektivet mellan ytan och kameran.

import * as THREE from "three";
import { GLSL_ATM, GLSL_HIMMEL } from "./atmosfar.js";
import { CELL_DX, CELL_DZ, extentM } from "./geometri.js";
import { TILE } from "./protokoll.js";

export const NIVAER = 9;
export const N = 128;          // rutor per sida och nivå
export const STEG0 = 2.0;      // m mellan hörnen i den finaste nivån
export const TORR = -1e6;      // vattenytan i en cell där inget vatten står

// GLSL-delarna delas med vattnet (vatten.js): gittret, höjden, nivåns
// hörnpunkt, markens färg och ljuset.
export const GLSL_BAS = /* glsl */ `
uniform ivec2 uCeller;
const float DX = ${CELL_DX.toFixed(9)};
const float DZ = ${CELL_DZ.toFixed(9)};
int wrapi(int a, int n) { return a - n * int(floor(float(a) / float(n))); }
`;

export const GLSL_HOJD = /* glsl */ `
uniform highp sampler2D uHojd;
float hc(int r, int c) {
  return texelFetch(uHojd, ivec2(wrapi(c, uCeller.x), wrapi(r, uCeller.y)), 0).r;
}
float cr(float p0, float p1, float p2, float p3, float t) {
  return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3
         + t * (3.0 * (p1 - p2) + p3 - p0)));
}
float radH(int r, float x) {
  float u = x / DX - 0.5 - 0.5 * float(wrapi(r, 2));
  float fc = floor(u);
  int c = int(fc);
  return cr(hc(r, c - 1), hc(r, c), hc(r, c + 1), hc(r, c + 2), u - fc);
}
float hojd(vec2 p) {
  float v = p.y / DZ - 0.5;
  float fr = floor(v);
  int r = int(fr);
  return cr(radH(r - 1, p.x), radH(r, p.x), radH(r + 1, p.x), radH(r + 2, p.x), v - fr);
}
`;

// Nivåns hörnpunkt i meter ur hörnets heltalsindex, med geomorfningen, och
// om punkten ligger i nästa finare nivås område (där den trycks ned).
export const GLSL_NIVA = /* glsl */ `
uniform vec2 uCentrum;     // nivåns centrum, m
uniform float uSteg;       // nivåns steg, m
uniform vec2 uInreC;       // nästa finare nivås centrum
uniform float uInreR;      // och halva bredd minus ett steg av denna nivå; 0 = ingen
vec2 nivaPunkt(vec2 idx) {
  // idx är heltalsindex i [0, N]; N/2 är jämnt, så pariteten följer det
  // globala gittret.
  vec2 q = idx - ${N / 2}.0;
  float dc = max(abs(q.x), abs(q.y)) / ${N / 2}.0;
  float morf = clamp((dc - 0.70) / 0.25, 0.0, 1.0);
  // Indexet morfas, inte positionen: helt morfad får en udda hörnpunkt
  // exakt samma aritmetik, och därmed samma bitar, som sin jämna granne.
  q -= fract(idx * 0.5) * 2.0 * morf;
  return uCentrum + q * uSteg;
}
bool iInre(vec2 p) {
  return uInreR > 0.0 && max(abs(p.x - uInreC.x), abs(p.y - uInreC.y)) < uInreR;
}
`;

export const GLSL_MARK = /* glsl */ `
uniform highp sampler2D uMark;   // R markfukt, G förna, B anspråk/4, A våt klass/3
uniform vec4 uNara;              // plantornas band: centrum (x, z), radie och toning, m; radie 0 = inget
vec4 mc(int r, int c) {
  return texelFetch(uMark, ivec2(wrapi(c, uCeller.x), wrapi(r, uCeller.y)), 0);
}
vec4 radM(int r, float x) {
  float u = x / DX - 0.5 - 0.5 * float(wrapi(r, 2));
  float fc = floor(u);
  int c = int(fc);
  return mix(mc(r, c), mc(r, c + 1), u - fc);
}
vec3 markAlbedo(vec2 p) {
  float v = p.y / DZ - 0.5;
  float fr = floor(v);
  int r = int(fr);
  vec4 m = mix(radM(r, p.x), radM(r + 1, p.x), v - fr);
  float fukt = m.r, forna = m.g, tack = clamp(m.b * 4.0, 0.0, 1.0), vat = m.a * 3.0;
  // Där plantorna ritas en och en bär de själva täckningen (flora.js), och
  // marken mellan dem är jord; tonas över samma sträcka som plantorna.
  if (uNara.z > 0.0) tack *= smoothstep(uNara.z - uNara.w, uNara.z, length(p - uNara.xy));
  vec3 jord = mix(vec3(0.42, 0.34, 0.25), vec3(0.20, 0.155, 0.11), fukt);
  vec3 alb = mix(jord, vec3(0.24, 0.17, 0.10), 0.6 * forna);
  alb = mix(alb, vec3(0.10, 0.19, 0.06), tack);
  return mix(alb, vec3(0.40, 0.37, 0.28), smoothstep(1.5, 2.5, vat));   // botten under sjö och hav
}
`;

export const GLSL_LJUS = /* glsl */ `
${GLSL_ATM}
${GLSL_HIMMEL}
uniform vec3 uKamera;
// En punkt i världen (m) som punkt i atmosfären (km): planetens centrum under
// kameran, och världens plana yta lagd på sfären, så att avlägsen mark ligger
// lika lågt mot horisonten som i himlens tabell.
vec3 atmPunkt(vec3 w) {
  vec2 d = (w.xz - uKamera.xz) / 1000.0;
  float h = max(w.y / 1000.0, 0.0005);
  return normalize(vec3(d.x, RP, d.y)) * (RP + h);
}
// Utstrålningen per albedo från en lambertsk yta med normalen n: solen genom
// luften och himlens instrålning, med himlen som en jämn kupol över ytan.
vec3 ljusAv(vec3 n, vec3 w) {
  vec3 Ts = transSol(atmPunkt(w), uSol);
  vec3 Eh = texture(uIrr, vec2(0.5)).rgb;
  return (Ts * max(0.0, dot(n, uSol)) + Eh * (0.5 + 0.5 * n.y)) / PI;
}
// Luftperspektivet: ytans ljus dämpat längs siktlinjen och luftens eget ljus
// lagt till, per pixel; sedan exponeringen.
//
// Världen ritas en gång. Torusen har ingen ny plats längre bort än halva
// världens minsta utsträckning (uVarldR, m) från kameran, bara samma platser
// igen. Där bortom ersätts ytan av himlen vid horisonten i samma riktning, som
// om sikten tog slut där, tonat över de sista 30 % (konvention, docs/bilden.md
// 11.3). Stillbilden (4) ritar på samma sätt bara inom 48 %.
uniform float uVarldR;
vec3 iLuft(vec3 col, vec3 w) {
  vec3 ro = atmPunkt(uKamera), pw = atmPunkt(w);
  vec3 rd = pw - ro;
  float t = length(rd);
  vec3 T = vec3(1.0), L = vec3(0.0);
  if (t > 1e-6) L = luftIntegral(ro, rd / t, t, 8, uSol, T);
  vec3 c = col * T + L;
  if (uVarldR > 0.0) {
    vec2 d = w.xz - uKamera.xz;
    float f = smoothstep(0.7 * uVarldR, uVarldR, length(d));
    if (f > 0.0) c = mix(c, himmelRad(normalize(vec3(d.x, 0.0, d.y))), f);
  }
  return c * exponering();
}
`;

const VERT = /* glsl */ `
${GLSL_BAS}
${GLSL_HOJD}
${GLSL_NIVA}
varying vec2 vP;
varying vec3 vN;
varying vec3 vW;
void main() {
  vec2 p = nivaPunkt(position.xz);
  float h = hojd(p);
  if (iInre(p)) h -= 5000.0;
  float e = max(1.0, uSteg);
  vN = normalize(vec3(hojd(p - vec2(e, 0.0)) - hojd(p + vec2(e, 0.0)), 2.0 * e,
                      hojd(p - vec2(0.0, e)) - hojd(p + vec2(0.0, e))));
  vP = p;
  vec4 w = vec4(p.x, h, p.y, 1.0);
  vW = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}
`;

const FRAG = /* glsl */ `
${GLSL_BAS}
${GLSL_MARK}
${GLSL_LJUS}
varying vec2 vP;
varying vec3 vN;
varying vec3 vW;
void main() {
  vec3 col = markAlbedo(vP) * ljusAv(normalize(vN), vW);
  gl_FragColor = vec4(iLuft(col, vW), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

export function nivaGeometri() {
  const pos = new Float32Array((N + 1) * (N + 1) * 3);
  let k = 0;
  for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) { pos[k++] = i; pos[k++] = 0; pos[k++] = j; }
  const idx = new Uint32Array(N * N * 6);
  k = 0;
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const a = j * (N + 1) + i, b = a + 1, c = a + N + 1, d = c + 1;
    idx[k++] = a; idx[k++] = c; idx[k++] = b; idx[k++] = b; idx[k++] = c; idx[k++] = d;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  // Hörnen flyttas i skuggaren; gränsen för bortsållningen gäller inte.
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e9);
  return g;
}

export class Terrang {
  constructor(scene, varld, atm) {
    this.varld = varld;
    const W = varld.width, H = varld.height;
    this.W = W; this.H = H;
    this.hojdData = new Float32Array(W * H);
    this.hojdTex = new THREE.DataTexture(this.hojdData, W, H, THREE.RedFormat, THREE.FloatType);
    this.hojdTex.minFilter = this.hojdTex.magFilter = THREE.NearestFilter;
    this.markData = new Uint8Array(W * H * 4);
    this.markTex = new THREE.DataTexture(this.markData, W, H, THREE.RGBAFormat, THREE.UnsignedByteType);
    this.markTex.minFilter = this.markTex.magFilter = THREE.NearestFilter;
    // Vattenytan i meter per cell (protokoll 14), TORR där inget vatten står.
    this.vattenData = new Float32Array(W * H).fill(TORR);
    this.vattenTex = new THREE.DataTexture(this.vattenData, W, H, THREE.RedFormat, THREE.FloatType);
    this.vattenTex.minFilter = this.vattenTex.magFilter = THREE.NearestFilter;
    const geo = nivaGeometri();
    this.uNara = { value: new THREE.Vector4(0, 0, 0, 0) };   // delas av alla nivåer och vattnet
    this.nivaer = [];
    for (let L = 0; L < NIVAER; L++) {
      const mat = new THREE.ShaderMaterial({
        vertexShader: VERT, fragmentShader: FRAG,
        uniforms: {
          uHojd: { value: this.hojdTex }, uMark: { value: this.markTex },
          uCeller: { value: new THREE.Vector2(W, H) },
          uCentrum: { value: new THREE.Vector2() }, uSteg: { value: STEG0 * 2 ** L },
          uKamera: { value: new THREE.Vector3() },
          uInreC: { value: new THREE.Vector2() }, uInreR: { value: 0 },
          uNara: this.uNara,
          ...atm.uniforms,
        },
      });
      // Där två nivåer överlappar vid den finares kant ska den finare synas:
      // de grövre trycks en aning bakåt i djupled.
      if (L > 0) {
        mat.polygonOffset = true;
        mat.polygonOffsetFactor = 1;
        mat.polygonOffsetUnits = 2 * L;
      }
      const mesh = new THREE.Mesh(geo, mat);
      mesh.frustumCulled = false;
      scene.add(mesh);
      this.nivaer.push(mesh);
    }
    this.hojdVersion = -1;
    this.markVersion = -1;
    this._laddaHojd(true);
    this._laddaMark(true);
  }

  // Höjden i meter i en punkt, samma funktion som skuggaren.
  hojdM(x, z) {
    const W = this.W, H = this.H, d = this.hojdData;
    const hc = (r, c) => d[(((r % H) + H) % H) * W + (((c % W) + W) % W)];
    const cr = (p0, p1, p2, p3, t) => p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3
      + t * (3 * (p1 - p2) + p3 - p0)));
    const radH = (r, x) => {
      const u = x / CELL_DX - 0.5 - 0.5 * (((r % 2) + 2) % 2);
      const c = Math.floor(u);
      return cr(hc(r, c - 1), hc(r, c), hc(r, c + 1), hc(r, c + 2), u - c);
    };
    const v = z / CELL_DZ - 0.5, r = Math.floor(v);
    return cr(radH(r - 1, x), radH(r, x), radH(r + 1, x), radH(r + 2, x), v - r);
  }

  _laddaHojd(alltid = false) {
    const v = this.varld, z = v.fields.elevation01;
    if (!z) return;
    const dirty = v.takeDirty("hojd");
    if (!alltid && dirty.length === 0) return;
    const lo = v.elevMin, span = v.elevMax - v.elevMin;
    for (let i = 0; i < z.length; i++) this.hojdData[i] = (lo + (z[i] / 65535) * span) * 10;
    this.hojdTex.needsUpdate = true;
  }

  _laddaMark(alltid = false) {
    const v = this.varld;
    const d1 = v.takeDirty("mark"), d2 = v.takeDirty("flora");
    if (!alltid && d1.length === 0 && d2.length === 0) return;
    const f = v.fields, n = v.nCells, o = this.markData;
    const soil = f.soil01, det = f.detritus01, cl = f.claimed, wet = f.wet_kind;
    for (let i = 0; i < n; i++) {
      o[4 * i] = soil ? soil[i] : 0;
      o[4 * i + 1] = det ? det[i] : 0;
      o[4 * i + 2] = cl ? cl[i] : 0;
      o[4 * i + 3] = wet ? wet[i] * 85 : 0;
    }
    this.markTex.needsUpdate = true;
    const y = f.vattenyta01;
    if (y) {
      // Samma skala som höjden: vattenytan är kvantiserad som elevation01.
      const lo = v.elevMin, span = v.elevMax - v.elevMin, d = this.vattenData;
      for (let i = 0; i < n; i++) d[i] = y[i] > 0 ? (lo + (y[i] / 65535) * span) * 10 : TORR;
      this.vattenTex.needsUpdate = true;
    }
  }

  update(kamPos, sedanLaddning) {
    if (sedanLaddning) { this._laddaHojd(); this._laddaMark(); }
    let inreC = null, inreR = 0;
    for (let L = 0; L < NIVAER; L++) {
      const s = STEG0 * 2 ** L, s2 = 2 * s;
      const cx = Math.round(kamPos.x / s2) * s2, cz = Math.round(kamPos.z / s2) * s2;
      const u = this.nivaer[L].material.uniforms;
      u.uCentrum.value.set(cx, cz);
      u.uKamera.value.copy(kamPos);
      if (inreC) { u.uInreC.value.copy(inreC); u.uInreR.value = inreR; }
      else u.uInreR.value = 0;
      inreC = u.uCentrum.value;
      // Nästa nivå (steget 2s) trycker ned sina hörn till ett av sina egna
      // steg innanför denna nivås kant.
      inreR = (N / 2) * s - 2 * s;
    }
  }

  // Rutorna terrängen vill ha: nivå efter avståndet till rutans mitt, med
  // torusens kortaste väg. En ruta är 64 celler, omkring 690 m.
  rutforfragan(kamPos) {
    const v = this.varld, [wM, hM] = extentM(v.width, v.height);
    const rutaM = TILE * CELL_DX;
    const rects = [];
    for (let ty = 0; ty < v.nty; ty++) for (let tx = 0; tx < v.ntx; tx++) {
      const mx = (tx + 0.5) * TILE * CELL_DX, mz = (ty + 0.5) * TILE * CELL_DZ;
      let dx = Math.abs(mx - kamPos.x) % wM, dz = Math.abs(mz - kamPos.z) % hM;
      dx = Math.min(dx, wM - dx); dz = Math.min(dz, hM - dz);
      const d = Math.max(0, Math.hypot(dx, dz) - 0.71 * rutaM);
      const L = Math.max(0, Math.min(6, Math.floor(Math.log2(Math.max(1, d / 1500)) + 1)));
      rects.push([tx, ty, tx + 1, ty + 1, d < 1500 ? 0 : L]);
    }
    return rects;
  }
}
