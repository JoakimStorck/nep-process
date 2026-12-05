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
// oavsett världens storlek.
//
// Texturerna. På den öppna regionen (P10 steg 7) täcker texturerna regionen
// och dess omland, (W + 2m) × (H + 2m) celler, och regionens cell (r, c) är
// texeln (c + m, r + m). Regionen är en sexhörning i sin ruta (0339), och
// rutans platser utanför den hör till omlandet. Bortom randen ritas omlandets
// höjd och vatten men ingen biologi; utanför omlandet klampas uppslaget, och
// ytan tonas där till himlen vid horisonten (`iLuft`). Randen själv är en
// svag linje i marken.
// På torusen tas positionen modulo världen i uppslaget.
//
// Markens färg är en konvention tills kronskiktet (C3) och plantorna (C1)
// finns: bar jord mörknar med markfukten, förnan drar mot brunt och
// täckningen (anspråket) mot grönt. Ljuset är solen ur bildrutan (A7) med en
// tid på dygnet som konvention, genom atmosfären (atmosfar.js, B4): solens
// direkta ljus dämpat längs vägen genom luften, himlens ljus över ytan och
// luftperspektivet mellan ytan och kameran.

import * as THREE from "three";
import { GLSL_ATM, GLSL_HIMMEL } from "./atmosfar.js";
import { CELL_DX, CELL_DZ, periodM } from "./geometri.js";
import { TILE } from "./protokoll.js";

export const NIVAER = 9;
export const N = 128;          // rutor per sida och nivå
// Kronskiktets lyft tonas in mellan dessa avstånd från kameran, m (0421,
// konvention, samma som 0357:s).
export const LYFT_NARA_M = [15, 120];
export const STEG0 = 2.0;      // m mellan hörnen i den finaste nivån
export const TORR = -1e6;      // vattenytan i en cell där inget vatten står
// Bladens färger i sRGB, delade av plantorna (flora.js) och kronskiktet
// (0359): styv och böjlig grön, och brunt mot låg bladandel.
export const BLADFARG = { styv: [52, 96, 38], bojlig: [112, 150, 60], brun: [150, 130, 80] };
const lin = (c) => ((c / 255 + 0.055) / 1.055) ** 2.4;
// Ljusets utsläckningskoefficient k, världens `light_extinction` (world.py,
// 0,5); täckningen 1 − e^(−kΛ) som i `vaxtgeometri`. Står här tills den går
// på tråden.
const LJUS_K = 0.5;

// GLSL-delarna delas med vattnet (vatten.js): gittret, höjden, nivåns
// hörnpunkt, markens färg och ljuset.
export const GLSL_BAS = /* glsl */ `
uniform ivec2 uCeller;   // texturernas mått, celler
uniform ivec2 uOff;      // omlandets bredd m: regionens (r, c) är texeln (c + m, r + m)
uniform int uTorus;      // 1 = torusen: uppslaget viks; 0 = öppen region: klampas
const float DX = ${CELL_DX.toFixed(9)};
const float DZ = ${CELL_DZ.toFixed(9)};
int wrapi(int a, int n) { return a - n * int(floor(float(a) / float(n))); }
ivec2 texel(int r, int c) {
  if (uTorus == 1) return ivec2(wrapi(c, uCeller.x), wrapi(r, uCeller.y));
  return ivec2(clamp(c + uOff.x, 0, uCeller.x - 1), clamp(r + uOff.y, 0, uCeller.y - 1));
}
`;

export const GLSL_HOJD = /* glsl */ `
uniform highp sampler2D uHojd;
float hc(int r, int c) {
  return texelFetch(uHojd, texel(r, c), 0).r;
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

// Kronskiktet (C3, 0357 och 0359) bär den bladyta som inte ritas som skott:
// tätheten är kΛ gånger den andel av cellens bladyta som plantorna inte
// ritar (flora.js räknar den ritade andelen per cell, `satRitad`). Marken
// lyfts med medelhöjden av den yta man ser uppifrån, cellens bladviktade
// höjd gånger täckningen 1 − e^(−täthet), interpolerad mellan cellcentrum.
export const GLSL_KRON = /* glsl */ `
uniform highp sampler2D uKron;      // R höjden m, G kΛ, B kronans b/R (0359)
uniform highp sampler2D uKronFarg;  // kronans albedo, linjärt RGB (0359)
uniform highp sampler2D uRitad;     // den ritade andelen av bladytan (0359)
vec4 radK(highp sampler2D t, int r, float x) {
  float u = x / DX - 0.5 - 0.5 * float(wrapi(r, 2));
  float fc = floor(u);
  int c = int(fc);
  return mix(texelFetch(t, texel(r, c), 0), texelFetch(t, texel(r, c + 1), 0), u - fc);
}
vec4 kronCell(highp sampler2D t, vec2 p) {
  float v = p.y / DZ - 0.5;
  float fr = floor(v);
  int r = int(fr);
  return mix(radK(t, r, p.x), radK(t, r + 1, p.x), v - fr);
}
float kronTathet(vec2 p, vec4 k) { return k.g * (1.0 - clamp(kronCell(uRitad, p).r, 0.0, 1.0)); }
float kronLyft(vec2 p) {
  vec4 k = kronCell(uKron, p);
  return k.r * (1.0 - exp(-kronTathet(p, k)));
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
uniform vec4 uRand;              // den sexhörniga randen: mitt (x, z), inradie m, på (w > 0)
vec4 mc(int r, int c) {
  return texelFetch(uMark, texel(r, c), 0);
}
vec4 radM(int r, float x) {
  float u = x / DX - 0.5 - 0.5 * float(wrapi(r, 2));
  float fc = floor(u);
  int c = int(fc);
  return mix(mc(r, c), mc(r, c + 1), u - fc);
}
vec3 markAlbedo(vec2 p, float utanTon) {
  float v = p.y / DZ - 0.5;
  float fr = floor(v);
  int r = int(fr);
  vec4 m = mix(radM(r, p.x), radM(r + 1, p.x), v - fr);
  float fukt = m.r, forna = m.g, tack = clamp(m.b * 4.0, 0.0, 1.0), vat = m.a * 3.0;
  // Täckningen bär marken även där plantorna ritas en och en: de ritade
  // skotten är ett stickprov, 3–18 % av bladytan (0351), och resten av
  // täckningen står under dem som markens gröna ton (0352).
  vec3 jord = mix(vec3(0.42, 0.34, 0.25), vec3(0.20, 0.155, 0.11), fukt);
  vec3 alb = mix(jord, vec3(0.24, 0.17, 0.10), 0.6 * forna);
  alb = mix(alb, vec3(0.10, 0.19, 0.06), tack * (1.0 - utanTon));
  return mix(alb, vec3(0.40, 0.37, 0.28), smoothstep(1.5, 2.5, vat));   // botten under sjö och hav
}
// Randen som en svag ljus linje, omkring en pixel bred på alla avstånd
// (konvention, docs/bilden.md 11.3). Sexhörningens sidor följer gittrets
// rader, så linjen går mellan randraden och ringen: inradien är R + ½
// radavstånd, med plana sidor upptill och nedtill.
vec3 medRand(vec3 alb, vec2 p) {
  if (uRand.w <= 0.0) return alb;
  vec2 q = abs(p - uRand.xy);
  float sd = max(q.y, dot(q, vec2(0.8660254, 0.5))) - uRand.z;
  float linje = 1.0 - smoothstep(0.75, 1.5, abs(sd) / max(fwidth(sd), 1e-4));
  return mix(alb, vec3(0.85, 0.80, 0.62), 0.35 * linje);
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
// Andelen av solskivan som syns från marken under punkten, ur terrängens
// skuggtextur (0354); 1 utan textur.
uniform sampler2D uSkugga;
uniform vec4 uSkuggaRuta;
uniform float uSkuggaLage;
float terrangSkugga(vec3 w) {
  if (uSkuggaLage < 0.5) return 1.0;
  return texture(uSkugga, (w.xz - uSkuggaRuta.xy) * uSkuggaRuta.zw).r;
}
// Plantornas skugga ur skuggkartan nära kameran (0355): punkten flyttas 5 cm
// mot solen, så att en yta inte skuggar sig själv, och jämförs med djupet i
// 3 × 3 texlar. Mot kartans kant tonas skuggan bort.
uniform sampler2D uSolKarta;
uniform mat4 uSolMatris;
uniform vec2 uSolKartaLage;
float plantSkugga(vec3 w) {
  if (uSolKartaLage.x < 0.5) return 1.0;
  vec4 c = uSolMatris * vec4(w + 0.05 * uSol, 1.0);
  vec3 p = c.xyz / c.w * 0.5 + 0.5;
  vec2 q = abs(p.xy - 0.5) * 2.0;
  float kant = smoothstep(0.7, 0.95, max(q.x, q.y));
  if (kant >= 1.0 || p.z >= 1.0) return 1.0;
  float s = 0.0;
  for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++)
    s += p.z <= texture(uSolKarta, p.xy + vec2(float(i), float(j)) * uSolKartaLage.y).r ? 1.0 : 0.0;
  return mix(s / 9.0, 1.0, kant);
}
float solSynlig(vec3 w) { return terrangSkugga(w) * plantSkugga(w); }
// Utstrålningen per albedo från en lambertsk yta med normalen n: solen genom
// luften, skymd av terrängen, och himlens instrålning, med himlen som en jämn
// kupol över ytan.
vec3 ljusAv(vec3 n, vec3 w) {
  vec3 Ts = transSol(atmPunkt(w), uSol);
  vec3 Eh = texture(uIrr, vec2(0.5)).rgb;
  return (Ts * solSynlig(w) * max(0.0, dot(n, uSol)) + Eh * (0.5 + 0.5 * n.y)) / PI;
}
// Bara himlens ljus, för det som solen inte når (kronskiktets skuggade delar).
vec3 himmelAv(vec3 n) {
  return texture(uIrr, vec2(0.5)).rgb * (0.5 + 0.5 * n.y) / PI;
}
// Luftperspektivet: ytans ljus dämpat längs siktlinjen och luftens eget ljus
// lagt till, per pixel; sedan exponeringen.
//
// Världen ritas en gång. Torusen har ingen ny plats längre bort än halva
// världens minsta utsträckning (uVarldR, m) från kameran, bara samma platser
// igen. Där bortom ersätts ytan av himlen vid horisonten i samma riktning, som
// om sikten tog slut där, tonat över de sista 30 % (konvention, docs/bilden.md
// 11.3). Stillbilden (4) ritar på samma sätt bara inom 48 %.
//
// Den öppna regionens omland tar slut vid sin kant (uKant: x0, z0, x1, z1, m);
// där tonas ytan på samma sätt till himlen över uKantTon m innanför kanten.
uniform float uVarldR;
uniform vec4 uKant;
uniform float uKantTon;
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
  if (uKant.z > uKant.x) {
    float k = min(min(w.x - uKant.x, uKant.z - w.x), min(w.z - uKant.y, uKant.w - w.z));
    float f = 1.0 - smoothstep(0.0, uKantTon, k);
    vec2 d = w.xz - uKamera.xz;
    if (f > 0.0 && dot(d, d) > 1.0) c = mix(c, himmelRad(normalize(vec3(d.x, 0.0, d.y))), f);
  }
  return c * exponering();
}
`;

const VERT = /* glsl */ `
${GLSL_BAS}
${GLSL_HOJD}
uniform vec3 uKamera;
${GLSL_KRON}
// Lyftet tonas in mellan ${LYFT_NARA_M[0]} och ${LYFT_NARA_M[1]} m från kameran (0421, som i 0357):
// nära kameran står plantorna och djuren på marken och syns hela, och den
// bladyta som inte ritas bär kronskiktet bara i markens ton och ljus.
float ytan(vec2 p) {
  return hojd(p) + kronLyft(p) * smoothstep(${LYFT_NARA_M[0].toFixed(1)}, ${LYFT_NARA_M[1].toFixed(1)}, length(p - uKamera.xz));
}
${GLSL_NIVA}
varying vec2 vP;
varying vec3 vN;
varying vec3 vW;
void main() {
  vec2 p = nivaPunkt(position.xz);
  float h = ytan(p);
  if (iInre(p)) h -= 5000.0;
  float e = max(1.0, uSteg);
  vN = normalize(vec3(ytan(p - vec2(e, 0.0)) - ytan(p + vec2(e, 0.0)), 2.0 * e,
                      ytan(p - vec2(0.0, e)) - ytan(p + vec2(0.0, e))));
  vP = p;
  vec4 w = vec4(p.x, h, p.y, 1.0);
  vW = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}
`;

// Kronskiktets ljus (C3, 0359): Li & Strahler (1992, refs/li-1992.pdf),
// fallet med slumpvis höjd (f = F, ekv. 13 och 15 med ΣΔ/nΓc = M). Kronorna är
// ellipsoider med b/R ur cellen och centrum på h = b (tuvan står på marken);
// tätheten λπR² är kΛ, så att marken syns med e^(−kΛ) rakt uppifrån, som
// ljuspasset räknar. Andelarna av pixeln:
//   Kg solbelyst mark    e^(−λπR²[sec θi' + sec θv' − O])      ekv. 3
//   Kc solbelyst krona   F · (1 − Kg)                          ekv. 12–13
//   Kt skuggad krona     (1 − e^(−λπR² sec θv')) − Kc
//   Kz skuggad mark      resten
// med θ' = atan(b/R · tan θ), överlappet O ur ekv. 4 (h/b = 1) och azimutens
// gräns ekv. 7. De solbelysta delarna får solen och himlen, de skuggade bara
// himlen.
const GLSL_LI = /* glsl */ `
vec4 liStrahler(float m, float q, vec3 w) {
  vec3 v = normalize(uKamera - w);
  float ci = max(uSol.y, 0.02), cv = max(v.y, 0.02);
  float ti = sqrt(1.0 - ci * ci) / ci, tv = sqrt(1.0 - cv * cv) / cv;
  float tip = q * ti, tvp = q * tv;
  float sip = sqrt(1.0 + tip * tip), svp = sqrt(1.0 + tvp * tvp);
  vec2 ai = uSol.xz, av = v.xz;
  float cphi = (length(ai) > 1e-4 && length(av) > 1e-4) ? dot(normalize(ai), normalize(av)) : 1.0;
  float phi = acos(clamp(cphi, -1.0, 1.0));
  float omax = min(sip, svp);
  float o0 = clamp(0.5 * (sip + svp - abs(tip - tvp)), 0.0, omax);
  float opi = clamp(0.5 * (sip + svp - (tip + tvp)), 0.0, omax);
  float grans = min(4.0 / max(q * (ti + tv), 1e-4), PI);
  float O = mix(o0, opi, clamp(phi / grans, 0.0, 1.0));
  float G = sip + svp - O;
  float Kg = exp(-m * G);
  float civ = (1.0 + tip * tvp * cphi) / (sip * svp);
  float F = 0.5 * (1.0 + civ) * svp / G;
  float Vc = 1.0 - exp(-m * svp);
  float Kc = min(F * (1.0 - Kg), Vc);
  return vec4(Kg, Kc, Vc - Kc, max(0.0, 1.0 - Kg - Vc));
}
`;

// Cellnätet (0360): en svag ljus linje längs gränsen mellan varje cell och
// dess närmaste granne, omkring en pixel bred, på och av med N. Gränsen är
// mittnormalen mellan de två närmaste cellcentrumen (Voronoi), avståndet
// till den (|p − c₂|² − |p − c₁|²) / (2 |c₂ − c₁|). Linjen tonas bort där
// cellerna blir mindre än omkring åtta bildpunkter.
const GLSL_NAT = /* glsl */ `
uniform float uNat;
float cellNat(vec2 p) {
  if (uNat < 0.5) return 0.0;
  int r0 = int(floor(p.y / DZ - 0.5));
  float d1 = 1e9, d2 = 1e9;
  vec2 c1 = vec2(0.0), c2 = vec2(0.0);
  for (int dr = -1; dr <= 2; dr++) {
    int r = r0 + dr;
    float udd = float(wrapi(r, 2));
    int c = int(floor(p.x / DX - 0.5 * udd + 0.5));
    for (int dc = -2; dc <= 1; dc++) {
      vec2 q = vec2((float(c + dc) + 0.5 + 0.5 * udd) * DX, (float(r) + 0.5) * DZ);
      float d = dot(p - q, p - q);
      if (d < d1) { d2 = d1; c2 = c1; d1 = d; c1 = q; }
      else if (d < d2) { d2 = d; c2 = q; }
    }
  }
  float s = (d2 - d1) / (2.0 * length(c2 - c1));
  float fw = max(fwidth(s), 1e-4);
  return (1.0 - smoothstep(0.75, 1.5, s / fw)) * (1.0 - smoothstep(DX / 12.0, DX / 6.0, fw));
}
`;

const FRAG = /* glsl */ `
${GLSL_BAS}
${GLSL_MARK}
${GLSL_LJUS}
${GLSL_KRON}
${GLSL_LI}
${GLSL_NAT}
varying vec2 vP;
varying vec3 vN;
varying vec3 vW;
void main() {
  vec3 n = normalize(vN), L = ljusAv(n, vW), H = himmelAv(n);
  vec4 k = kronCell(uKron, vP);
  vec4 K = liStrahler(kronTathet(vP, k), max(k.b, 0.02), vW);
  vec3 G = medRand(markAlbedo(vP, 1.0), vP), C = kronCell(uKronFarg, vP).rgb;
  vec3 col = (K.x * G + K.y * C) * L + (K.w * G + K.z * C) * H;
  col = mix(col, vec3(0.75, 0.75, 0.70) * (L + H) * 0.5, 0.35 * cellNat(vP));
  gl_FragColor = vec4(iLuft(col, vW), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// Terrängens egen skugga (C5, 0354): för varje texel marscherar strålen mot
// solen över samma yta som terrängen (Catmull-Rom), från 2 m med steg som
// växer 15 % per steg till omkring 1,6 km. Synligheten är andelen av
// solskivan över horisonten i strålens riktning: 0,5 + Δh / (s · 2α), där
// 2α = 0,53° är solskivans vinkeldiameter (SOL_R i atmosfar.js), alltså
// halvskuggan av en punktformig kant.
const SKUGGA_VERT = /* glsl */ `
varying vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;
const SKUGGA_FRAG = /* glsl */ `
${GLSL_BAS}
${GLSL_HOJD}
uniform vec3 uSol;
uniform vec4 uRuta;    // texturens hörn (x0, z0) och mått (bredd, djup), m
varying vec2 vUv;
const float SOL_D = 2.0 * 0.004654;
void main() {
  vec2 p = uRuta.xy + vUv * uRuta.zw;
  float ly = length(uSol.xz);
  if (uSol.y <= 0.0 || ly < 1e-4) { gl_FragColor = vec4(1.0); return; }
  vec2 d = uSol.xz / ly;
  float tanE = uSol.y / ly;
  float h0 = hojd(p) + 0.05;
  float vis = 1.0, s = 2.0;
  for (int i = 0; i < 48; i++) {
    float dh = h0 + s * tanE - hojd(p + d * s);
    vis = min(vis, clamp(0.5 + dh / (SOL_D * s), 0.0, 1.0));
    if (vis <= 0.0) break;
    s *= 1.15;
  }
  gl_FragColor = vec4(vec3(vis), 1.0);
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
    const W = varld.width, H = varld.height, m = varld.omlandM;
    this.W = W; this.H = H; this.m = m;
    // Texturernas mått: regionen och omlandet på båda sidor.
    const TW = W + 2 * m, TH = H + 2 * m;
    this.TW = TW; this.TH = TH;
    this.oppen = varld.oppen;
    // Texlar som inte är regionens celler: omlandet runt rutan och rutans
    // platser utanför sexhörningen. Där står omlandets höjd och vatten kvar.
    this.mask = varld.mask;
    this.utanfor = null;
    if (m > 0) {
      this.utanfor = new Uint8Array(TW * TH).fill(1);
      for (let i = 0; i < W * H; i++) if (!this.mask || this.mask[i]) this.utanfor[this._tx(i)] = 0;
    }
    this.hojdData = new Float32Array(TW * TH);
    this.hojdTex = new THREE.DataTexture(this.hojdData, TW, TH, THREE.RedFormat, THREE.FloatType);
    this.hojdTex.minFilter = this.hojdTex.magFilter = THREE.NearestFilter;
    this.markData = new Uint8Array(TW * TH * 4);
    this.markTex = new THREE.DataTexture(this.markData, TW, TH, THREE.RGBAFormat, THREE.UnsignedByteType);
    this.markTex.minFilter = this.markTex.magFilter = THREE.NearestFilter;
    // Vattenytan i meter per cell (protokoll 14), TORR där inget vatten står.
    this.vattenData = new Float32Array(TW * TH).fill(TORR);
    this.vattenTex = new THREE.DataTexture(this.vattenData, TW, TH, THREE.RedFormat, THREE.FloatType);
    this.vattenTex.minFilter = this.vattenTex.magFilter = THREE.NearestFilter;
    // Kronskiktet per cell, noll utanför regionen: lyftet i meter (0357), kΛ
    // och kronans b/R, och kronans albedo (0359).
    this.kronData = new Float32Array(4 * TW * TH);
    this.kronTex = new THREE.DataTexture(this.kronData, TW, TH, THREE.RGBAFormat, THREE.FloatType);
    this.kronTex.minFilter = this.kronTex.magFilter = THREE.NearestFilter;
    this.kronFargData = new Float32Array(4 * TW * TH);
    this.kronFargTex = new THREE.DataTexture(this.kronFargData, TW, TH, THREE.RGBAFormat, THREE.FloatType);
    this.kronFargTex.minFilter = this.kronFargTex.magFilter = THREE.NearestFilter;
    this.ritadData = new Float32Array(TW * TH);
    this.ritadTex = new THREE.DataTexture(this.ritadData, TW, TH, THREE.RedFormat, THREE.FloatType);
    this.ritadTex.minFilter = this.ritadTex.magFilter = THREE.NearestFilter;
    const geo = nivaGeometri();
    this.uNara = { value: new THREE.Vector4(0, 0, 0, 0) };   // delas av alla nivåer och vattnet
    this.uNat = { value: 0 };                                 // cellnätet på (1) eller av (0360)
    this.nivaer = [];
    for (let L = 0; L < NIVAER; L++) {
      const mat = new THREE.ShaderMaterial({
        vertexShader: VERT, fragmentShader: FRAG,
        uniforms: {
          uHojd: { value: this.hojdTex }, uMark: { value: this.markTex }, uKron: { value: this.kronTex }, uKronFarg: { value: this.kronFargTex }, uRitad: { value: this.ritadTex },
          uCeller: { value: new THREE.Vector2(TW, TH) },
          uOff: { value: new THREE.Vector2(m, m) },
          uTorus: { value: this.oppen ? 0 : 1 },
          uRand: { value: varld.radie > 0
            ? new THREE.Vector4((varld.radie + 0.5 + 0.5 * (varld.radie & 1)) * CELL_DX,
                (varld.radie + 0.5) * CELL_DZ, (varld.radie + 0.5) * CELL_DZ, 1)
            : new THREE.Vector4(0, 0, 0, 0) },
          uCentrum: { value: new THREE.Vector2() }, uSteg: { value: STEG0 * 2 ** L },
          uKamera: { value: new THREE.Vector3() },
          uInreC: { value: new THREE.Vector2() }, uInreR: { value: 0 },
          uNara: this.uNara, uNat: this.uNat,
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
    // Skuggtexturen: två texlar per cell över hela texturens yta.
    this.atm = atm;
    const SW = Math.min(2048, 2 * TW), SH = Math.min(2048, 2 * TH);
    const wrap = this.oppen ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
    this.skuggaMal = new THREE.WebGLRenderTarget(SW, SH, {
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false,
      wrapS: wrap, wrapT: wrap,
    });
    const x0 = -m * CELL_DX, z0 = -m * CELL_DZ;
    const bredd = this.oppen ? (TW + 0.5) * CELL_DX : W * CELL_DX, djup = TH * CELL_DZ;
    this.skuggaMat = new THREE.ShaderMaterial({
      vertexShader: SKUGGA_VERT, fragmentShader: SKUGGA_FRAG, depthTest: false, depthWrite: false,
      uniforms: {
        uHojd: { value: this.hojdTex }, uCeller: { value: new THREE.Vector2(TW, TH) },
        uOff: { value: new THREE.Vector2(m, m) }, uTorus: { value: this.oppen ? 0 : 1 },
        uSol: atm.uniforms.uSol, uRuta: { value: new THREE.Vector4(x0, z0, bredd, djup) },
      },
    });
    atm.uniforms.uSkugga.value = this.skuggaMal.texture;
    atm.uniforms.uSkuggaRuta.value.set(x0, z0, 1 / bredd, 1 / djup);
    atm.uniforms.uSkuggaLage.value = 0;
    this.skuggaSol = null;      // solen när skuggan senast räknades
    this.skuggaSmutsig = true;
    this.skuggaT = 0;
    this._laddaOmland();
    this._laddaHojd(true);
    this._laddaMark(true);
  }

  // Höjden i meter i en punkt, samma funktion som skuggaren.
  hojdM(x, z) {
    const W = this.W, H = this.H, d = this.hojdData, m = this.m, TW = this.TW, TH = this.TH;
    const hc = this.oppen
      ? (r, c) => d[Math.min(TH - 1, Math.max(0, r + m)) * TW + Math.min(TW - 1, Math.max(0, c + m))]
      : (r, c) => d[(((r % H) + H) % H) * W + (((c % W) + W) % W)];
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

  // Regionens cell i texturen.
  // Den ritade andelen av varje cells bladyta (flora.js), per regionens cell.
  satRitad(a) {
    const mk = this.mask, d = this.ritadData;
    for (let i = 0; i < a.length; i++) if (!mk || mk[i]) d[this._tx(i)] = a[i];
    this.ritadTex.needsUpdate = true;
  }

  _tx(i) {
    if (this.m === 0) return i;
    const r = Math.floor(i / this.W), c = i - r * this.W;
    return (r + this.m) * this.TW + c + this.m;
  }

  // Omlandet, en gång: höjden, vattnet och våtklassen bortom randen. Regionens
  // egna celler skrivs sedan över av rutorna.
  _laddaOmland() {
    const om = this.varld.omland;
    if (!om) return;
    const v = this.varld, lo = v.elevMin, span = v.elevMax - v.elevMin;
    for (let i = 0; i < this.TW * this.TH; i++) {
      this.hojdData[i] = (lo + (om.hojd[i] / 65535) * span) * 10;
      this.vattenData[i] = om.yta[i] > 0 ? (lo + (om.yta[i] / 65535) * span) * 10 : TORR;
      this.markData[4 * i + 3] = om.vat[i] * 85;
    }
    this.hojdTex.needsUpdate = true;
    this.vattenTex.needsUpdate = true;
    this.markTex.needsUpdate = true;
  }

  _laddaHojd(alltid = false) {
    const v = this.varld, z = v.fields.elevation01;
    if (!z) return;
    const dirty = v.takeDirty("hojd");
    if (!alltid && dirty.length === 0) return;
    const lo = v.elevMin, span = v.elevMax - v.elevMin;
    const mk = this.mask;
    for (let i = 0; i < z.length; i++) {
      if (mk && !mk[i]) continue;
      this.hojdData[this._tx(i)] = (lo + (z[i] / 65535) * span) * 10;
    }
    this.hojdTex.needsUpdate = true;
    this.skuggaSmutsig = true;
  }

  // Skuggan räknas om när höjden ändrats, eller när solen vridit sig mer än
  // 0,25° och minst en sekund gått.
  _skugga() {
    const sol = this.atm.uniforms.uSol.value, t = performance.now();
    if (!this.skuggaSmutsig) {
      if (this.skuggaSol && sol.dot(this.skuggaSol) > Math.cos(0.25 * Math.PI / 180)) return;
      if (t - this.skuggaT < 1000) return;
    }
    this.atm._kor(this.skuggaMat, this.skuggaMal);
    this.skuggaSol = sol.clone();
    this.skuggaSmutsig = false;
    this.skuggaT = t;
    this.skuggaAntal = (this.skuggaAntal || 0) + 1;
    this.atm.uniforms.uSkuggaLage.value = 1;
  }

  _laddaMark(alltid = false) {
    const v = this.varld;
    const d1 = v.takeDirty("mark"), d2 = v.takeDirty("flora");
    if (!alltid && d1.length === 0 && d2.length === 0) return;
    const f = v.fields, n = v.nCells, o = this.markData;
    const soil = f.soil01, det = f.detritus01, cl = f.claimed, wet = f.wet_kind;
    let fuktSum = 0, fuktN = 0;
    const mk = this.mask;
    for (let i = 0; i < n; i++) {
      if (mk && !mk[i]) continue;
      const j = this._tx(i);
      o[4 * j] = soil ? soil[i] : 0;
      o[4 * j + 1] = det ? det[i] : 0;
      o[4 * j + 2] = cl ? cl[i] : 0;
      o[4 * j + 3] = wet ? wet[i] * 85 : 0;
      if (soil && (!wet || wet[i] === 0)) { fuktSum += soil[i]; fuktN++; }
    }
    // Bortom randen finns ingen markfukt i modellen; marken där får
    // regionens medelfukt på land, så att randen inte syns som en
    // fuktgräns (konvention). Förnan och täckningen är noll: ingen biologi.
    if (this.utanfor) {
      const medel = fuktN > 0 ? Math.round(fuktSum / fuktN) : 0, ut = this.utanfor;
      for (let j = 0; j < ut.length; j++) if (ut[j]) o[4 * j] = medel;
    }
    this.markTex.needsUpdate = true;
    const L = v.value("kron_lai"), Hk = v.value("kron_hojd"), Rk = v.value("kron_radie");
    const Sk = v.value("kron_struktur"), Bk = v.value("kron_bladandel"), Dk = v.value("kron_dod");
    if (L && Hk && Rk && Sk && Bk) {
      const kd = this.kronData, fd = this.kronFargData;
      const styv = BLADFARG.styv.map(lin), boj = BLADFARG.bojlig.map(lin), brun = BLADFARG.brun.map(lin);
      for (let i = 0; i < n; i++) {
        if (mk && !mk[i]) continue;
        const j = 4 * this._tx(i);
        // Kronskiktet är det stående: levande och döda blad (0361, 0363).
        const ld = Dk ? Dk[i] : 0, ls = L[i] + ld;
        if (!(ls > 0)) { kd[j] = kd[j + 1] = kd[j + 2] = 0; continue; }
        kd[j] = 2 ** Hk[i];
        kd[j + 1] = LJUS_K * ls;
        kd[j + 2] = kd[j] / (2 * 2 ** Rk[i]);
        // Kronans färg som plantornas blad (flora.js), med tonen i medel (1):
        // de levande efter strukturen, de döda i halmens färg efter sin andel.
        const t = Math.min(1, Math.max(0, (Sk[i] - 0.35) / 0.3)), st = t * t * (3 - 2 * t), da = ld / ls;
        for (let c = 0; c < 3; c++) fd[j + c] = boj[c] + (styv[c] - boj[c]) * st + (brun[c] - (boj[c] + (styv[c] - boj[c]) * st)) * da;
      }
      this.kronTex.needsUpdate = true;
      this.kronFargTex.needsUpdate = true;
    }
    const y = f.vattenyta01;
    if (y) {
      // Samma skala som höjden: vattenytan är kvantiserad som elevation01.
      const lo = v.elevMin, span = v.elevMax - v.elevMin, d = this.vattenData;
      for (let i = 0; i < n; i++) {
        if (mk && !mk[i]) continue;
        d[this._tx(i)] = y[i] > 0 ? (lo + (y[i] / 65535) * span) * 10 : TORR;
      }
      this.vattenTex.needsUpdate = true;
    }
  }

  update(kamPos, sedanLaddning) {
    if (sedanLaddning) { this._laddaHojd(); this._laddaMark(); }
    this._skugga();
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
  // torusens kortaste väg (på den öppna regionen den raka). En ruta är 64 celler, omkring 690 m.
  rutforfragan(kamPos) {
    const v = this.varld, [wM, hM] = periodM(v);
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
