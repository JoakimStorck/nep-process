// atmosfar.js — himlen och luften (docs/bilden.md 12, P9 B4).
//
// Atmosfären är Hillaires (2020) i Bruneton & Neyrets (2008) form: luft
// (Rayleigh), aerosol (Mie) och ozon över en sfärisk planet. Två tabeller
// räknas en gång: transmissionen mot atmosfärens topp per höjd och riktning,
// och flerspridningen Ψ_ms per höjd och solhöjd (Hillaire avsnitt 5.5: andra
// ordningens ljus och överföringen f_ms, Ψ = L₂/(1 − f_ms)). Varje bild räknas
// himlens tabell kring kameran och markens instrålning från himlen. Ljuset
// mellan kameran och en yta (luftperspektivet) räknas per pixel längs
// siktlinjen med samma integral.
//
// Talen för luften och ozonet är Hillaires referensatmosfär (jordens), här
// skrivna ur minnet av hans och Brunetons publicerade kod och inte kontrollerade
// mot artikeln, som saknas i refs/. Aerosolen är konvention: dess täthet vid
// marken sätts så att sikten blir SIKT_KM enligt Koschmieder
// (V = 3,912/σ vid 550 nm, avsnitt 9.3), med Hillaires skalhöjd, albedo och
// asymmetri. Himlen är klar: molnen modelleras inte (solskenskvoten visas
// men används inte).
//
// Enheter: km i atmosfären, solens instrålning vid toppen är 1 per
// färgkanal. Exponeringen är som en kamera med automatik: markens
// instrålning (sol plus himmel) ger exponeringen, så att en grå yta ser lika
// ljus ut vid middag och i skymning, ned till en gräns (konvention).

import * as THREE from "three";

export const SIKT_KM = 30.0;
const RP = 6360.0, RA = 6460.0;
const RAY_S = [5.802e-3, 13.558e-3, 33.1e-3];     // 1/km vid havsytan, 680/550/440 nm
const RAY_H = 8.0;
const MIE_H = 1.2, MIE_G = 0.8, MIE_ALB = 3.996 / 4.40;
const OZ_A = [0.650e-3, 1.881e-3, 0.085e-3];
// Aerosolens utsläckning vid marken: det som fattas till σ = 3,912/V vid 550 nm.
export const SIGMA_550 = 3.912 / SIKT_KM;
const MIE_E = SIGMA_550 - RAY_S[1];
const MIE_S = MIE_E * MIE_ALB;
const MARK_ALB = 0.2;          // markens albedo i flerspridningen, konvention
const E_MIN = 2e-3;            // exponeringens gräns i mörker, konvention
const SOL_R = 0.004654;        // solens vinkelradie, rad

const f = (x) => x.toExponential(6);
const v3 = (a) => `vec3(${a.map(f).join(", ")})`;

export const GLSL_ATM = /* glsl */ `
const float RP = ${RP.toFixed(1)};
const float RA = ${RA.toFixed(1)};
const float PI = 3.14159265358979;
const vec3 RAY_S = ${v3(RAY_S)};
const float MIE_S = ${f(MIE_S)};
const float MIE_E = ${f(MIE_E)};
const vec3 OZ_A = ${v3(OZ_A)};
uniform highp sampler2D uTrans;
uniform highp sampler2D uMs;
void medium(float h, out vec3 sR, out float sM, out vec3 sT) {
  float dR = exp(-h / ${RAY_H.toFixed(2)});
  float dM = exp(-h / ${MIE_H.toFixed(2)});
  float dO = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  sR = RAY_S * dR;
  sM = MIE_S * dM;
  sT = sR + vec3(MIE_E * dM) + OZ_A * dO;
}
// Närmaste skärning framåt med sfären, eller −1.
float sfarIn(vec3 ro, vec3 rd, float R) {
  float b = dot(ro, rd), c = dot(ro, ro) - R * R, d = b * b - c;
  if (d < 0.0) return -1.0;
  float s = sqrt(d), t0 = -b - s, t1 = -b + s;
  return t0 > 0.0 ? t0 : (t1 > 0.0 ? t1 : -1.0);
}
float sfarUt(vec3 ro, vec3 rd, float R) {
  float b = dot(ro, rd), c = dot(ro, ro) - R * R, d = b * b - c;
  return d < 0.0 ? 0.0 : max(0.0, -b + sqrt(d));
}
vec2 transUV(float r, float mu) {
  float H = sqrt(RA * RA - RP * RP);
  float rho = sqrt(max(0.0, r * r - RP * RP));
  float disc = r * r * (mu * mu - 1.0) + RA * RA;
  float d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
  float dmin = RA - r, dmax = rho + H;
  return vec2((d - dmin) / max(dmax - dmin, 1e-6), rho / H);
}
// Solens transmission till en punkt (km, planetens centrum i origo), med
// planetens skugga.
vec3 transSol(vec3 p, vec3 s) {
  if (sfarIn(p, s, RP) > 0.0) return vec3(0.0);
  float r = length(p);
  return texture(uTrans, transUV(r, dot(p / r, s))).rgb;
}
vec3 msAv(vec3 p, vec3 s) {
  float r = length(p);
  return texture(uMs, vec2(dot(p / r, s) * 0.5 + 0.5, clamp((r - RP) / (RA - RP), 0.0, 1.0))).rgb;
}
float fasR(float c) { return 3.0 / (16.0 * PI) * (1.0 + c * c); }
float fasM(float c) {
  float g = ${MIE_G.toFixed(3)}, g2 = g * g;
  return 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + c * c)
       / ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}
// Ljuset som sprids in längs en stråle från ro, sträckan tmax, i N steg som
// tätnar mot kameran; T är transmissionen längs hela strålen. Per steg
// integreras källan analytiskt med stegets utsläckning (Hillaire 5.4).
vec3 luftIntegral(vec3 ro, vec3 rd, float tmax, int N, vec3 s, out vec3 T) {
  float c = dot(rd, s);
  float pR = fasR(c), pM = fasM(c);
  vec3 L = vec3(0.0);
  T = vec3(1.0);
  float t0 = 0.0;
  for (int i = 1; i <= N; i++) {
    float u = float(i) / float(N);
    float t1 = tmax * u * u;
    float dt = t1 - t0;
    vec3 p = ro + rd * (0.5 * (t0 + t1));
    vec3 sR, sT; float sM;
    medium(length(p) - RP, sR, sM, sT);
    vec3 S = (sR * pR + sM * pM) * transSol(p, s) + (sR + sM) * msAv(p, s);
    vec3 Ts = exp(-sT * dt);
    L += T * (S - S * Ts) / max(sT, vec3(1e-9));
    T *= Ts;
    t0 = t1;
  }
  return L;
}
`;

// Tabellernas uppslag mot himlens tabell, och det som skuggarna för mark,
// vatten och djur behöver: punkten i atmosfären, solens och himlens ljus,
// luftperspektivet och exponeringen.
export const GLSL_HIMMEL = /* glsl */ `
uniform highp sampler2D uSky;
uniform highp sampler2D uIrr;
uniform vec3 uSol;
uniform float uKamH;      // kamerans höjd över havet, km
vec2 skyUV(vec3 dir) {
  float r = RP + uKamH;
  float vh = sqrt(max(r * r - RP * RP, 0.0));
  float beta = acos(clamp(vh / r, 0.0, 1.0));
  float zha = PI - beta;
  float zen = acos(clamp(dir.y, -1.0, 1.0));
  float v;
  if (zen < zha) v = 0.5 * (1.0 - sqrt(max(0.0, 1.0 - zen / zha)));
  else v = 0.5 + 0.5 * sqrt(clamp((zen - zha) / beta, 0.0, 1.0));
  vec2 a = dir.xz, b = uSol.xz;
  float la = length(a), lb = length(b);
  float cphi = (la > 1e-6 && lb > 1e-6) ? dot(a, b) / (la * lb) : 1.0;
  float phi = acos(clamp(cphi, -1.0, 1.0));
  return vec2(sqrt(phi / PI), v);
}
vec3 himmelRad(vec3 dir) { return texture(uSky, skyUV(dir)).rgb; }
float exponering() {
  return ${Math.PI.toFixed(6)} / max(texture(uIrr, vec2(0.5)).a, ${E_MIN.toExponential(3)});
}
`;

const QUAD_VERT = /* glsl */ `
varying vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;

const TRANS_FRAG = /* glsl */ `
${GLSL_ATM}
varying vec2 vUv;
void main() {
  float H = sqrt(RA * RA - RP * RP);
  float rho = H * vUv.y;
  float r = sqrt(rho * rho + RP * RP);
  float dmin = RA - r, dmax = rho + H;
  float d = dmin + vUv.x * (dmax - dmin);
  float mu = d <= 0.0 ? 1.0 : clamp((H * H - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);
  vec3 ro = vec3(0.0, r, 0.0), rd = vec3(sqrt(1.0 - mu * mu), mu, 0.0);
  float t = sfarUt(ro, rd, RA);
  vec3 tau = vec3(0.0);
  const int N = 64;
  for (int i = 0; i < N; i++) {
    vec3 p = ro + rd * (float(i) + 0.5) * t / float(N);
    vec3 sR, sT; float sM;
    medium(length(p) - RP, sR, sM, sT);
    tau += sT * t / float(N);
  }
  gl_FragColor = vec4(exp(-tau), 1.0);
}
`;

const MS_FRAG = /* glsl */ `
${GLSL_ATM}
varying vec2 vUv;
void main() {
  float mus = vUv.x * 2.0 - 1.0;
  float r = RP + max(vUv.y * (RA - RP), 0.001);
  vec3 ro = vec3(0.0, r, 0.0), s = vec3(sqrt(max(0.0, 1.0 - mus * mus)), mus, 0.0);
  const float PU = 1.0 / (4.0 * PI);
  vec3 L2 = vec3(0.0), fms = vec3(0.0);
  const int NT = 8, NP = 8, NS = 20;
  for (int i = 0; i < NT; i++) for (int j = 0; j < NP; j++) {
    float ct = 1.0 - 2.0 * (float(i) + 0.5) / float(NT);
    float st = sqrt(1.0 - ct * ct), ph = 2.0 * PI * (float(j) + 0.5) / float(NP);
    vec3 rd = vec3(st * cos(ph), ct, st * sin(ph));
    float tg = sfarIn(ro, rd, RP);
    float t = tg > 0.0 ? tg : sfarUt(ro, rd, RA);
    vec3 L = vec3(0.0), F = vec3(0.0), T = vec3(1.0);
    float dt = t / float(NS);
    for (int k = 0; k < NS; k++) {
      vec3 p = ro + rd * (float(k) + 0.5) * dt;
      vec3 sR, sT; float sM;
      medium(length(p) - RP, sR, sM, sT);
      vec3 sS = sR + vec3(sM);
      vec3 Ts = exp(-sT * dt);
      vec3 S = sS * transSol(p, s) * PU;
      vec3 inv = 1.0 / max(sT, vec3(1e-9));
      L += T * (S - S * Ts) * inv;
      F += T * (sS - sS * Ts) * inv;
      T *= Ts;
    }
    if (tg > 0.0) {
      vec3 pg = ro + rd * tg;
      L += T * transSol(pg, s) * max(0.0, dot(normalize(pg), s)) * ${MARK_ALB.toFixed(3)} / PI;
    }
    L2 += L / float(NT * NP);
    fms += F / float(NT * NP);
  }
  gl_FragColor = vec4(L2 / (1.0 - fms), 1.0);
}
`;

const SKY_FRAG = /* glsl */ `
${GLSL_ATM}
uniform float uKamH;
uniform float uSolMu;
varying vec2 vUv;
void main() {
  float r = RP + uKamH;
  float vh = sqrt(max(r * r - RP * RP, 0.0));
  float beta = acos(clamp(vh / r, 0.0, 1.0));
  float zha = PI - beta;
  float zen;
  if (vUv.y < 0.5) { float c = 1.0 - 2.0 * vUv.y; zen = zha * (1.0 - c * c); }
  else { float c = 2.0 * vUv.y - 1.0; zen = zha + beta * c * c; }
  float phi = PI * vUv.x * vUv.x;
  vec3 rd = vec3(sin(zen) * cos(phi), cos(zen), sin(zen) * sin(phi));
  vec3 s = vec3(sqrt(max(0.0, 1.0 - uSolMu * uSolMu)), uSolMu, 0.0);
  vec3 ro = vec3(0.0, r, 0.0);
  float tg = sfarIn(ro, rd, RP);
  float t = tg > 0.0 ? tg : sfarUt(ro, rd, RA);
  vec3 T;
  gl_FragColor = vec4(luftIntegral(ro, rd, t, 40, s, T), 1.0);
}
`;

// Markens instrålning per enhet sol: himlen över ett vågrätt plan (rgb) och
// dess luminans plus solens direkta del (a), som exponeringen läser.
const IRR_FRAG = /* glsl */ `
${GLSL_ATM}
${GLSL_HIMMEL}
varying vec2 vUv;
void main() {
  vec3 E = vec3(0.0);
  const int NT = 16, NP = 32;
  float dth = 0.5 * PI / float(NT), dph = 2.0 * PI / float(NP);
  for (int i = 0; i < NT; i++) for (int j = 0; j < NP; j++) {
    float th = (float(i) + 0.5) * dth, ph = (float(j) + 0.5) * dph;
    vec3 d = vec3(sin(th) * cos(ph), cos(th), sin(th) * sin(ph));
    E += himmelRad(d) * cos(th) * sin(th) * dth * dph;
  }
  vec3 sol = transSol(vec3(0.0, RP + uKamH, 0.0), uSol) * max(0.0, uSol.y);
  const vec3 LUM = vec3(0.2126, 0.7152, 0.0722);
  gl_FragColor = vec4(E, dot(E + sol, LUM));
}
`;

const HIMMEL_VERT = /* glsl */ `
varying vec3 vDir;
void main() {
  vDir = position;
  vec4 p = projectionMatrix * vec4(mat3(viewMatrix) * position, 1.0);
  gl_Position = p.xyww;
}
`;

const HIMMEL_FRAG = /* glsl */ `
${GLSL_ATM}
${GLSL_HIMMEL}
varying vec3 vDir;
void main() {
  vec3 d = normalize(vDir);
  vec3 L = himmelRad(d);
  // Solskivan: instrålningen delad på skivans rymdvinkel, genom luften.
  if (dot(d, uSol) > ${Math.cos(SOL_R).toFixed(9)}) {
    L += transSol(vec3(0.0, RP + uKamH, 0.0), uSol) / ${(Math.PI * SOL_R * SOL_R).toExponential(6)};
  }
  gl_FragColor = vec4(L * exponering(), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

function mal(w, h) {
  const t = new THREE.WebGLRenderTarget(w, h, {
    type: THREE.HalfFloatType, format: THREE.RGBAFormat,
    minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
    wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping,
    depthBuffer: false,
  });
  return t;
}

// En vit texel: full synlighet tills terrängen räknat sin skugga.
function vit() {
  const t = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  t.needsUpdate = true;
  return t;
}

export class Atmosfar {
  constructor(renderer, scene) {
    this.renderer = renderer;
    this.trans = mal(256, 64);
    this.ms = mal(32, 32);
    this.sky = mal(192, 108);
    this.irr = mal(1, 1);
    this.uniforms = {
      uTrans: { value: this.trans.texture },
      uMs: { value: this.ms.texture },
      uSky: { value: this.sky.texture },
      uIrr: { value: this.irr.texture },
      uSol: { value: new THREE.Vector3(0, 1, 0) },
      uKamH: { value: 0.002 },
      // Halva världens minsta utsträckning, m; bortom den ritas himlen vid
      // horisonten i stället för ytan (terrang.js, iLuft). 0 = ingen gräns.
      uVarldR: { value: 0 },
      // Den öppna regionens omland: dess kant (x0, z0, x1, z1), m, och
      // tonens bredd; bortom kanten ritas himlen vid horisonten. x1 <= x0 = ingen.
      uKant: { value: new THREE.Vector4(0, 0, 0, 0) },
      uKantTon: { value: 1 },
      // Solens synlighet över marken (terrang.js, 0354): skuggtexturen, dess
      // ruta (x0, z0, 1/bredd, 1/djup, m) och läget, 0 = ingen skugga.
      uSkugga: { value: vit() },
      uSkuggaRuta: { value: new THREE.Vector4(0, 0, 1, 1) },
      uSkuggaLage: { value: 0 },
      // Plantornas skuggkarta från solen (flora.js, 0355): djupet, matrisen
      // från världen till kartans rum och läget (på, texelns storlek i uv).
      uSolKarta: { value: vit() },
      uSolMatris: { value: new THREE.Matrix4() },
      uSolKartaLage: { value: new THREE.Vector2(0, 0) },
    };
    this.quadKam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.quadScen = new THREE.Scene();
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
    this.quad.frustumCulled = false;
    this.quadScen.add(this.quad);
    const pass = (frag, extra = {}) => new THREE.ShaderMaterial({
      vertexShader: QUAD_VERT, fragmentShader: frag, depthTest: false, depthWrite: false,
      uniforms: { ...this.uniforms, ...extra },
    });
    this.transMat = pass(TRANS_FRAG);
    this.msMat = pass(MS_FRAG);
    this.uSolMu = { value: 1.0 };
    this.skyMat = pass(SKY_FRAG, { uSolMu: this.uSolMu });
    this.irrMat = pass(IRR_FRAG);
    this._kor(this.transMat, this.trans);
    this._kor(this.msMat, this.ms);

    const hm = new THREE.ShaderMaterial({
      vertexShader: HIMMEL_VERT, fragmentShader: HIMMEL_FRAG,
      uniforms: this.uniforms, side: THREE.BackSide, depthWrite: false,
    });
    this.himmel = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 24), hm);
    this.himmel.frustumCulled = false;
    this.himmel.renderOrder = -1;
    scene.add(this.himmel);
  }

  _kor(mat, mal) {
    const r = this.renderer, forra = r.getRenderTarget();
    this.quad.material = mat;
    r.setRenderTarget(mal);
    r.render(this.quadScen, this.quadKam);
    r.setRenderTarget(forra);
  }

  setSol(riktning) {
    this.uniforms.uSol.value.copy(riktning).normalize();
  }

  // Himlens tabell och markens instrålning, för kamerans höjd och solen.
  update(kamPos) {
    this.uniforms.uKamH.value = Math.max(0.002, kamPos.y / 1000);
    this.uSolMu.value = this.uniforms.uSol.value.y;
    this._kor(this.skyMat, this.sky);
    this._kor(this.irrMat, this.irr);
  }
}
