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
// om när kön är tom.
//
// Plantan ritas som de skott den består av, vart och ett i sin storlek
// (0344–0351). Modellens tal: skottets höjd h (`phenotype.skott_hojd`),
// antalet skott n (`viewframe.skott_antal`), skottets bladyta a med alla blad
// kvar och stjälkens diameter d (`viewframe.skott_form`, protokoll 22),
// bladandelen och plantans del av cellens täckta yta (radien r ur
// `vaxtgeometri`). Resten är konvention, efter gräsplantans byggnad
// (Kelvinsongs schema "Grassy grass plant", Wikimedia Commons):
// - skottet är en stjälk med diametern d och L blad som sitter omväxlande:
//   i två rader (180°) när skottet är böjligt, som gräsets, och i spiral
//   (137,5°) när det är styvt. Styvheten är s_styv = smoothstep(0,35; 0,65;
//   struktur), och strukturen följer av höjden sedan 0344;
// - bladen fäster längs stjälken, för böjliga skott från basen till knappt
//   halva höjden (gräsets slidor), för styva upp till nio tiondelar. Ljuset
//   lägger bladen jämnt från marken till höjden (0342), och bladen täcker
//   tillsammans den sträckan;
// - bladets yta är a/L. Längden och bredden följer ur ytan och kvoten
//   längd/bredd, 20 för böjliga och 2,5 för styva skott (geometriskt medel
//   däremellan); formen är 1 − t² längs bladet (gräsets strå) eller sin(πt)
//   (bladskiva), med ytan 0,65 av längd · bredd;
// - bladet lämnar stjälken 20° (böjligt) till 55° (styvt) från lodlinjen och
//   böjer sig nedåt längs längden, mer för böjliga blad. Bladet når inte
//   över 1,05 h; ett blad som skulle göra det lutas ut;
// - betet tar bladens toppar: längden går ned med bladandelen;
// - skottens fötter sprids över plantans fläck (radien 0,75 r) i en R2-följd,
//   så att de första K av dem täcker fläcken jämnt hur många som än ritas;
// - plantan ritas med alla sina skott upp till ett tak som faller med
//   avståndet: 1 024 inom 6 m, 256 till 25 m, 64 till 90 m, 16 bortom 120 m
//   och 4 i mellanbandet, med 6, 4, 3, 3 respektive 2 blad per skott (0353).
//   Taket glesnar steglöst inom varje nivå mot nästa nivås. Ritas färre skott
//   än plantan har, breddas bladen med n/K, högst 6 gånger (16 i
//   mellanbandet), så att den ritade bladytan blir modellens; det som inte
//   ryms saknas i bilden;
// - höjden är modellens ±10 % mellan skotten (konvention);
// - färgen är stillbildens: styv (52, 96, 38), böjlig (112, 150, 60), ±20 %
//   ur tonen och ±10 % mellan bladen; ett blad är stående dött och ritas i
//   halmens färg (150, 130, 80) med sannolikheten lika med de dödas andel av
//   bladytan (0363), och betade blad är kortare; stjälken mot (96, 74, 50)
//   när skottet är styvt;
//   formen mörknar mot marken (0,5 av ljuset längst ned), konvention för
//   självskugga.
// Ljuset är markens (sol och himmel, terrang.js) plus återkastet från marken
// på de ytor som vänder sig nedåt, med markens albedo 0,2 (konvention).
// Plantorna står på terrängens yta under sin plats. De ritade skotten är ett
// stickprov av bladen; den del av cellens bladyta som inte ritas bär
// kronskiktet (terrang.js, 0359), och den ritade andelen räknas här per cell
// (`_ritad`).

import * as THREE from "three";
import { COL_SPACING, METER_PER_ENHET, ROW_SPACING, cellAtM, cellCenterM, periodM } from "./geometri.js";
import { TILE } from "./protokoll.js";
import { BLADFARG, GLSL_LJUS } from "./terrang.js";

export const NARA_M = 300;        // närbandets radie, m (docs/bilden.md 9.6)
export const MELLAN_M = 1500;     // mellanbandets
const OMBE_M = 25;                // ny närcirkel när kameran flyttat så långt
const TONING_M = 60;
const TONING_MELLAN_M = 200;
// Närbandets nivåer efter avståndet när bildrutan kommer: mallens skott K och
// blad L per skott, segment S per blad, glesningen (från, till m, K i nästa
// nivå), bladens största breddning och bitarnas sida i meter.
const NIVAER = [
  { tillM: 12, K: 1024, L: 6, S: 4, lod: [6, 12, 256], bredMax: 6, bitM: 16 },
  { tillM: 40, K: 256, L: 4, S: 3, lod: [25, 40, 64], bredMax: 6, bitM: 30 },
  { tillM: 120, K: 64, L: 3, S: 2, lod: [90, 120, 16], bredMax: 6, bitM: 50 },
  { tillM: Infinity, K: 16, L: 3, S: 1, lod: [0, 1, 16], bredMax: 6, bitM: 75 },
];
const MELLAN = { K: 4, L: 2, S: 1, lod: [0, 1, 4], bredMax: 16, bitM: 250 };
// Plantornas skuggkarta (0355): halva bredden i meter kring kameran, texlar
// per sida, och de nivåer som kastar skugga (till 120 m).
const SKUGGA_R = 50, SKUGGA_N = 4096, SKUGGA_NIVAER = 3;
const SKUGGA_DJUP_FRAG = /* glsl */ `void main() { gl_FragColor = vec4(1.0); }`;
// Bladytan och diametern i närbandets 8-bitarsfält (viewframe `_WIRE_U8`).
const YTA_Q = [-24, 4], D_Q = [-16, -2];

// Den andel av en plantas bladyta som ritas: mallens K skott, avtonade mot
// lod-nivåns tak med avståndet som i SKOTT_VERT, med bladen breddade högst
// bredMax gånger. Samma uttryck som hörnskuggaren.
function ritadAndel(nv, n, d) {
  const t = Math.min(1, Math.max(0, (d - nv.lod[0]) / Math.max(1e-6, nv.lod[1] - nv.lod[0])));
  const K = Math.floor(nv.K + (nv.lod[2] - nv.K) * t * t * (3 - 2 * t) + 0.5);
  return Math.min(1, K * nv.bredMax / n);
}

const lin = (c) => ((c / 255 + 0.055) / 1.055) ** 2.4;
const rgb = (a) => new THREE.Vector3(...a.map(lin));

const GLSL_FORM = /* glsl */ `
attribute vec4 iA;     // x m, mark m, z m, höjd h m
attribute vec4 iB;     // täckt radie r m, bladandel, struktur, ton
attribute vec4 iC;     // log2 n, bladyta per skott a m², stjälkens diameter d m, de dödas andel
attribute vec4 aS;     // skottets nummer, bladets nummer (−1 stjälken), t längs bladet, sida ±1
uniform vec2 uVarld;
uniform vec3 uStyv, uBojlig, uBrun, uStam;
uniform float uK, uL;  // skott per planta och blad per skott i mallen
uniform vec3 uLod;     // glesningen: från, till (m) och K i nästa nivå
uniform float uBredMax;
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
float hash(float x) { return fract(sin(x * 12.9898 + 4.1414) * 43758.5453); }
vec3 bladfarg() {
  return mix(uBojlig, uStyv, styvhet()) * (0.8 + 0.4 * iB.w);
}
const vec4 BORT = vec4(0.0, 0.0, 2.0, 1.0);   // utanför klippningen
`;

const SKOTT_VERT = /* glsl */ `
${GLSL_LJUS}
${GLSL_FORM}
void main() {
  vec3 bas = platsen();
  float dist = length(bas.xz - uKamera.xz);
  // Mellanbandet ritar inte det närbandet ensamt ritar.
  if (uBand > 0.5 && dist < uNaraR - uToning) { gl_Position = BORT; return; }
  float n = max(1.0, exp2(iC.x));
  float Kn = floor(mix(uK, uLod.z, smoothstep(uLod.x, uLod.y, dist)) + 0.5);
  float K = max(1.0, min(Kn, floor(n + 0.5)));
  float k = aS.x;
  if (k >= K) { gl_Position = BORT; return; }
  float st = styvhet(), ton = iB.w;
  float hk = hash(ton * 91.7 + k * 1.37);
  float H = max(0.01, iA.w * (0.9 + 0.2 * hk));
  // Foten: R2-följden, vars början alltid är jämnt spridd över fläcken.
  float u = fract(0.5 + k * 0.7548777 + ton), v = fract(0.5 + k * 0.5698403 + 3.1 * ton);
  float rb = (K > 1.0 ? 0.75 : 0.0) * iB.x * sqrt(u);
  vec3 fot = bas + vec3(rb * cos(6.2832 * v), 0.0, rb * sin(6.2832 * v));
  float L = uL;
  float fasteLag = 0.03, fasteSpann = mix(0.45, 0.8, st);
  vec3 w, nn;
  float ao;
  if (aS.y < 0.0) {
    // Stjälken: ett band mot kameran med diametern d, till det översta
    // bladets fäste.
    float top = H * (mix(fasteLag, 0.1, st) + fasteSpann * (L - 0.5) / L);
    vec2 mot = uKamera.xz - fot.xz;
    mot = length(mot) > 1e-4 ? normalize(mot) : vec2(1.0, 0.0);
    vec3 sid = vec3(-mot.y, 0.0, mot.x);
    w = fot + vec3(0.0, aS.z * top, 0.0) + sid * (0.5 * iC.z * aS.w);
    nn = vec3(mot.x, 0.0, mot.y);
    vCol = mix(bladfarg(), uStam, st);
    ao = aS.z * top / H;
  } else {
    float j = aS.y, t = aS.z;
    float q = (j + 0.5) / L;
    float z0 = H * (mix(fasteLag, 0.1, st) + fasteSpann * q);
    float phi = 6.2832 * hk + j * mix(3.14159, 2.39996, st) + 0.3 * (hash(k + 7.1 * j + ton) - 0.5);
    vec2 dir = vec2(cos(phi), sin(phi));
    float rho = exp(mix(log(20.0), log(2.5), st));
    float ell = sqrt(iC.y / L * rho / 0.65);
    float wmax = ell / rho * clamp(n / K, 1.0, uBredMax);
    ell *= iB.y;
    if (ell < 1e-4) { gl_Position = BORT; return; }
    float th0 = radians(mix(20.0, 55.0, st)) + 0.2 * (hash(j + 3.3 * k + ton) - 0.5);
    float g = ell * mix(0.55, 0.2, st);
    float c0 = cos(th0), s0 = sin(th0);
    float ts = clamp(ell * c0 / (2.0 * g), 0.0, 1.0);
    float vmax = ell * ts * c0 - g * ts * ts;
    float sig = vmax > 1e-6 ? clamp((1.05 * H - z0) / vmax, 0.0, 1.0) : 1.0;
    float vv = sig * (ell * t * c0 - g * t * t);
    float uu = ell * t * s0 + 0.3 * g * t * t;
    float wt = wmax * mix(1.0 - t * t, sin(3.14159 * t), st);
    vec3 sid = vec3(-dir.y, 0.0, dir.x);
    w = fot + vec3(dir.x * uu, z0 + vv, dir.y * uu) + sid * (0.5 * wt * aS.w);
    float a = ell * s0 + 0.6 * g * t, b = sig * (ell * c0 - 2.0 * g * t);
    nn = normalize(vec3(-dir.x * b, a, -dir.y * b));
    // De stående döda (0361, 0363): ett blad är dött med sannolikheten lika
    // med de dödas andel av plantans bladyta, valt ur bladets och skottets
    // nummer, och ritas i halmens färg. Betade blad är kortare, inte bruna.
    bool dott = hash(17.3 * j + 2.9 * k + 31.7 * ton) < iC.w;
    vCol = (dott ? uBrun * (0.8 + 0.3 * hash(k + 9.1 * j)) : bladfarg())
           * (0.9 + 0.2 * hash(5.3 * j + k + ton));
    ao = (z0 + vv) / H;
  }
  vW = w;
  vN = nn;
  vAo = mix(0.5, 1.0, clamp(ao, 0.0, 1.0));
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

// En plantas mall: K skott, vart och ett en stjälk (ett band om två
// trianglar) och L blad om S segment. Hörnen bär bara sina nummer (`aS`:
// skottet, bladet eller −1 för stjälken, t längs bladet och sidan ±1);
// skuggaren bygger formen ur plantans tal.
function skottMall(K, L, S) {
  const aS = [], idx = [];
  let v = 0;
  const hörn = (k, j, t, sid) => { aS.push(k, j, t, sid); return v++; };
  for (let k = 0; k < K; k++) {
    const a = hörn(k, -1, 0, -1), b = hörn(k, -1, 0, 1), c = hörn(k, -1, 1, -1), d = hörn(k, -1, 1, 1);
    idx.push(a, b, c, b, d, c);
    for (let j = 0; j < L; j++) {
      const b0 = v;
      for (let i = 0; i <= S; i++) { hörn(k, j, i / S, -1); hörn(k, j, i / S, 1); }
      for (let i = 0; i < S; i++) {
        const e = b0 + 2 * i;
        idx.push(e, e + 1, e + 2, e + 1, e + 3, e + 2);
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(3 * v), 3));
  g.setAttribute("aS", new THREE.Float32BufferAttribute(aS, 4));
  g.setIndex(idx);
  return g;
}

// Ett band: plantorna, var och en ur mallen `niva`, i kvadratiska bitar med sidan
// `bitM` meter. Varje bit är ett eget instansat nät med en gränssfär, så att
// three.js hoppar över bitar utanför synfältet (mätt 3 december: 21–39 % av
// plantorna ligger i synfältet) och ritar de synliga bitarna närmast först.
// Banden fylls i en gemensam lista (`reserv`, `A`, `B`, `C`), och `klar`
// fördelar den på bitarna.
class Band {
  constructor(scene, uniforms, niva, band, skuggScen = null) {
    this.scene = scene;
    this.skuggScen = skuggScen;
    this.geo = skottMall(niva.K, niva.L, niva.S);
    this.bitM = niva.bitM;
    this.mat = new THREE.ShaderMaterial({
      vertexShader: SKOTT_VERT, fragmentShader: FRAG, side: THREE.DoubleSide,
      uniforms: { ...uniforms, uBand: { value: band }, uK: { value: niva.K }, uL: { value: niva.L },
                  uLod: { value: new THREE.Vector3(...niva.lod) },
                  uBredMax: { value: niva.bredMax } },
    });
    // Skuggpasset ritar samma skott med samma uniformer, utan färg.
    this.skuggMat = skuggScen ? new THREE.ShaderMaterial({
      vertexShader: SKOTT_VERT, fragmentShader: SKUGGA_DJUP_FRAG, side: THREE.DoubleSide,
      uniforms: this.mat.uniforms,
    }) : null;
    this.bitar = new Map();     // nyckel -> { mesh, skugga, A, B, C, kap }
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
    this.C = new Float32Array(4 * this.kap);
    this.nyckel = new Float64Array(this.kap);
  }

  _bit(nyckel, n) {
    let b = this.bitar.get(nyckel);
    if (b && b.kap >= n) return b;
    if (b) {
      this.scene.remove(b.mesh);
      if (b.skugga) this.skuggScen.remove(b.skugga);
      b.mesh.geometry.dispose();
    }
    const kap = Math.max(64, n, b ? 2 * b.kap : 0);
    b = { kap, A: new Float32Array(4 * kap), B: new Float32Array(4 * kap), C: new Float32Array(4 * kap) };
    const bas = this.geo, g = new THREE.InstancedBufferGeometry();
    g.index = bas.index;
    for (const k of ["position", "aS"]) g.setAttribute(k, bas.getAttribute(k));
    g.setAttribute("iA", new THREE.InstancedBufferAttribute(b.A, 4).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("iB", new THREE.InstancedBufferAttribute(b.B, 4).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("iC", new THREE.InstancedBufferAttribute(b.C, 4).setUsage(THREE.DynamicDrawUsage));
    g.instanceCount = 0;
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 0);
    // Skuggaren läser inte modellmatrisen: nätets plats är bitens mitt, och
    // den används bara till gallringen och till ordningen närmast först.
    b.mesh = new THREE.Mesh(g, this.mat);
    b.mesh.visible = this.synligt;
    this.scene.add(b.mesh);
    if (this.skuggScen) {
      b.skugga = new THREE.Mesh(g, this.skuggMat);
      this.skuggScen.add(b.skugga);
    }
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
      for (let c = 0; c < 4; c++) {
        b.A[4 * j + c] = A[4 * i + c]; b.B[4 * j + c] = B[4 * i + c]; b.C[4 * j + c] = C[4 * i + c];
      }
      const x = A[4 * i], y = A[4 * i + 1], z = A[4 * i + 2];
      if (x < f.x0) f.x0 = x; if (x > f.x1) f.x1 = x;
      if (z < f.z0) f.z0 = z; if (z > f.z1) f.z1 = z;
      if (y < f.y0) f.y0 = y;
      if (y + 1.2 * A[4 * i + 3] > f.y1) f.y1 = y + 1.2 * A[4 * i + 3];
      // Bladen når högst √(a · 20 / (3 · 0,65)) från foten (L ≥ 3).
      const rr = B[4 * i] + Math.sqrt(10.3 * C[4 * i + 1]);
      if (rr > f.r) f.r = rr;
    }
    for (const [key, b] of this.bitar) {
      const f = fyllt.get(key), g = b.mesh.geometry;
      if (!f) {
        g.instanceCount = 0; b.mesh.visible = false;
        if (b.skugga) b.skugga.visible = false;
        continue;
      }
      for (const a of ["iA", "iB", "iC"]) g.getAttribute(a).needsUpdate = true;
      g.instanceCount = f.j;
      b.mesh.visible = this.synligt;
      b.mesh.position.set(0.5 * (f.x0 + f.x1), 0.5 * (f.y0 + f.y1), 0.5 * (f.z0 + f.z1));
      g.boundingSphere.radius = 0.5 * Math.hypot(f.x1 - f.x0 + 2 * f.r, f.y1 - f.y0, f.z1 - f.z0 + 2 * f.r);
      if (b.skugga) { b.skugga.visible = b.mesh.visible; b.skugga.position.copy(b.mesh.position); }
    }
  }

  synlig(v) {
    this.synligt = v;
    for (const b of this.bitar.values()) {
      b.mesh.visible = v && b.mesh.geometry.instanceCount > 0;
      if (b.skugga) b.skugga.visible = b.mesh.visible;
    }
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
    this.rutor = new Map();     // mellanbandet: ruta -> Float32Array(12 n)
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
      uStyv: { value: rgb(BLADFARG.styv) },
      uBojlig: { value: rgb(BLADFARG.bojlig) },
      uBrun: { value: rgb(BLADFARG.brun) },
      uStam: { value: rgb([96, 74, 50]) },   // stjälkarna
      uNaraR: { value: NARA_M },
      uToning: { value: TONING_M },
      uMellanR: { value: MELLAN_M },
      uToningMellan: { value: TONING_MELLAN_M },
    };
    this.uniforms = u;
    // Skuggkartan från solen (0355): de närmaste nivåerna ritas i en egen scen
    // från en ortografisk kamera längs solens riktning.
    this.atm = atm;
    this.skuggScen = new THREE.Scene();
    this.skuggKam = new THREE.OrthographicCamera(-SKUGGA_R, SKUGGA_R, SKUGGA_R, -SKUGGA_R, 1, 2000);
    this.skuggMal = new THREE.WebGLRenderTarget(SKUGGA_N, SKUGGA_N, { depthBuffer: true });
    this.skuggMal.depthTexture = new THREE.DepthTexture(SKUGGA_N, SKUGGA_N);
    this.skuggMal.depthTexture.type = THREE.UnsignedIntType;
    this.skuggMal.depthTexture.minFilter = this.skuggMal.depthTexture.magFilter = THREE.NearestFilter;
    // Närbandet i nivåer efter avståndet när bildrutan kommer.
    this.nivaer = NIVAER.map((nv, i) => new Band(scene, u, nv, 0, i < SKUGGA_NIVAER ? this.skuggScen : null));
    this.mellan = new Band(scene, u, MELLAN, 1);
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
    for (const nv of this.nivaer) nv.klar(0);
    this.mellan.klar(0);
    this.antal = this.antalMellan = 0;
    // Bladytan per cell i modellen och ritad, i närbandet och mellanbandet.
    const nc = varld.width * varld.height;
    this.ritad = { modN: new Float32Array(nc), ritN: new Float32Array(nc), modM: new Float32Array(nc),
                   ritM: new Float32Array(nc), andel: new Float32Array(nc), naraCeller: [] };
  }

  // Den ritade andelen per cell till terrängen: närbandets där cellen ligger
  // inom bandets mitt, annars mellanbandets, och noll där inget ritas.
  _ritadUt() {
    const R = this.ritad, v = this.varld;
    if (!R || !this.terrang) return;
    const k = this.kamera.pos, [pw, ph] = periodM(v), rN = NARA_M - TONING_M / 2;
    const W = v.width;
    for (let c = 0; c < R.andel.length; c++) {
      let a = R.modM[c] > 0 ? R.ritM[c] / R.modM[c] : 0;
      if (R.modN[c] > 0) {
        const [x, z] = cellCenterM(Math.floor(c / W), c % W);
        let dx = Math.abs(x - k.x) % pw, dz = Math.abs(z - k.z) % ph;
        dx = Math.min(dx, pw - dx); dz = Math.min(dz, ph - dz);
        if (Math.hypot(dx, dz) < rN) a = R.ritN[c] / R.modN[c];
      }
      R.andel[c] = a;
    }
    this.terrang.satRitad(R.andel);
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

  // Bildrutans närband blir instanser, i nivåerna efter avståndet.
  ruta(m) {
    const a = m.arrays, id = a.flora_nara_id;
    const n = id ? id.length : 0;
    const X = a.flora_nara_x, Y = a.flora_nara_y, L = a.flora_nara_hojd, R = a.flora_nara_krona;
    const BL = a.flora_nara_blad, S = a.flora_nara_struktur, T = a.flora_nara_ton;
    const SK = a.flora_nara_skott, SY = a.flora_nara_skott_yta, SD = a.flora_nara_skott_d;
    const DD = a.flora_nara_dod;
    const k = this.kamera.pos, [pw, ph] = [this.uniforms.uVarld.value.x, this.uniforms.uVarld.value.y];
    const NV = this.nivaer, nn = NV.map(() => 0);
    for (const nv of NV) nv.reserv(n);
    const RD = this.ritad;
    if (RD) {
      for (const c of RD.naraCeller) RD.modN[c] = RD.ritN[c] = 0;
      RD.naraCeller = [];
    }
    for (let i = 0; i < n; i++) {
      const x = X[i] * METER_PER_ENHET, z = Y[i] * METER_PER_ENHET;
      let dx = Math.abs(x - k.x) % pw, dz = Math.abs(z - k.z) % ph;
      dx = Math.min(dx, pw - dx); dz = Math.min(dz, ph - dz);
      const d = Math.hypot(dx, dz);
      let v = 0;
      while (d >= NIVAER[v].tillM) v++;
      const B0 = NV[v], j = nn[v]++;
      if (RD) {
        const ns = Math.max(1, SK ? 2 ** (SK[i] / 255 * 16) : 1);
        const a = SY ? 2 ** (YTA_Q[0] + SY[i] / 255 * (YTA_Q[1] - YTA_Q[0])) : 0.01;
        const c = cellAtM(x, z, this.varld.width, this.varld.height), w = ns * a * BL[i] / 255;
        if (RD.modN[c] === 0) RD.naraCeller.push(c);
        RD.modN[c] += w;
        RD.ritN[c] += w * ritadAndel(NIVAER[v], ns, d);
      }
      B0.A[4 * j] = x;
      B0.A[4 * j + 1] = this.ground(x, z);
      B0.A[4 * j + 2] = z;
      B0.A[4 * j + 3] = L[i];
      B0.B[4 * j] = R[i];
      B0.B[4 * j + 1] = BL[i] / 255;
      B0.B[4 * j + 2] = S[i] / 255;
      B0.B[4 * j + 3] = T[i] / 255;
      B0.C[4 * j] = SK ? SK[i] / 255 * 16 : 0;
      B0.C[4 * j + 1] = SY ? 2 ** (YTA_Q[0] + SY[i] / 255 * (YTA_Q[1] - YTA_Q[0])) : 0.01;
      B0.C[4 * j + 2] = SD ? 2 ** (D_Q[0] + SD[i] / 255 * (D_Q[1] - D_Q[0])) : 0.002;
      B0.C[4 * j + 3] = DD ? DD[i] / 255 : 0;
    }
    NV.forEach((nv, v) => nv.klar(nn[v], k, pw, ph));
    this.antal = n;
    this.antalNiva = nn;
    this._ritadUt();
  }

  // Skuggkartan för den här bilden: kameran står 1 km mot solen från en punkt
  // under betraktaren, låst till kartans texelrutnät så att skuggorna inte
  // fladdrar när betraktaren rör sig. Ingen karta när solen står under 1°.
  skugga(renderer) {
    const u = this.atm.uniforms, sol = u.uSol.value, lage = u.uSolKartaLage.value;
    if (sol.y < 0.017 || !this.terrang) { lage.x = 0; return; }
    const k = this.kamera.pos, kam = this.skuggKam;
    const c = new THREE.Vector3(k.x, this.ground(k.x, k.z), k.z);
    kam.up.set(0, Math.abs(sol.y) > 0.99 ? 0 : 1, Math.abs(sol.y) > 0.99 ? 1 : 0);
    kam.position.copy(c).addScaledVector(sol, 1000);
    kam.lookAt(c);
    kam.updateMatrixWorld();
    // Lås mitten till rutnätet i kamerans eget plan.
    const texel = 2 * SKUGGA_R / SKUGGA_N;
    const hoger = new THREE.Vector3().setFromMatrixColumn(kam.matrixWorld, 0);
    const upp = new THREE.Vector3().setFromMatrixColumn(kam.matrixWorld, 1);
    const a = c.dot(hoger), b = c.dot(upp);
    c.addScaledVector(hoger, Math.round(a / texel) * texel - a).addScaledVector(upp, Math.round(b / texel) * texel - b);
    kam.position.copy(c).addScaledVector(sol, 1000);
    kam.lookAt(c);
    kam.updateMatrixWorld();
    kam.updateProjectionMatrix();
    u.uSolMatris.value.multiplyMatrices(kam.projectionMatrix, kam.matrixWorldInverse);
    const forra = renderer.getRenderTarget();
    renderer.setRenderTarget(this.skuggMal);
    renderer.clear();
    renderer.render(this.skuggScen, kam);
    renderer.setRenderTarget(forra);
    u.uSolKarta.value = this.skuggMal.depthTexture;
    lage.set(1, 1 / SKUGGA_N);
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
      const d = new Float32Array(12 * n);
      for (let i = 0; i < n; i++) {
        const x = (x0 + deq("x", i)) * METER_PER_ENHET, z = (y0 + deq("y", i)) * METER_PER_ENHET;
        d[12 * i] = x;
        d[12 * i + 1] = this.ground(x, z);
        d[12 * i + 2] = z;
        d[12 * i + 3] = deq("hojd", i);
        d[12 * i + 4] = deq("krona", i);
        d[12 * i + 5] = deq("blad", i);
        d[12 * i + 6] = deq("struktur", i);
        d[12 * i + 7] = deq("ton", i);
        d[12 * i + 8] = deq("skott", i);
        d[12 * i + 9] = f.skott_yta ? 2 ** deq("skott_yta", i) : 0.01;
        d[12 * i + 10] = f.skott_d ? 2 ** deq("skott_d", i) : 0.002;
        d[12 * i + 11] = f.dod ? deq("dod", i) : 0;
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
    for (const d of this.rutor.values()) n += d.length / 12;
    const M = this.mellan, R = this.ritad, v = this.varld;
    M.reserv(n);
    if (R) { R.modM.fill(0); R.ritM.fill(0); }
    let o = 0;
    for (const d of this.rutor.values()) {
      for (let i = 0; i < d.length; i += 12) {
        if (R) {
          const ns = Math.max(1, 2 ** d[i + 8]), w = ns * d[i + 9] * d[i + 5];
          const c = cellAtM(d[i], d[i + 2], v.width, v.height);
          R.modM[c] += w;
          R.ritM[c] += w * ritadAndel(MELLAN, ns, Infinity);
        }
        M.A[o] = d[i]; M.A[o + 1] = d[i + 1]; M.A[o + 2] = d[i + 2]; M.A[o + 3] = d[i + 3];
        M.B[o] = d[i + 4]; M.B[o + 1] = d[i + 5]; M.B[o + 2] = d[i + 6]; M.B[o + 3] = d[i + 7];
        M.C[o] = d[i + 8]; M.C[o + 1] = d[i + 9]; M.C[o + 2] = d[i + 10]; M.C[o + 3] = d[i + 11];
        o += 4;
      }
    }
    const u = this.uniforms.uVarld.value;
    M.klar(n, k, u.x, u.y);
    this.mellanMitt = [k.x, k.z];
    this.antalMellan = n;
    this._ritadUt();
  }
}
