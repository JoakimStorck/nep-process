// vatten.js — vattnet: en yta på vattnets egen nivå (docs/bilden.md 11, P9 B3).
//
// Ytan. Servern skickar vattenytans höjd per cell (protokoll 14): havets nivå,
// sjöns magasinsnivå, fårans Manningdjup ovanpå marken. Mellan cellcentrum är
// ytan medlet av de våta grannarnas yta, viktat som markens färg (linjärt i
// raden och mellan två rader). Torra celler räknas inte: en sjö är plan ända
// ut till stranden. Vattnet ritas där ytan ligger över terrängens yta, så
// stranden går där terrängen möter vattnets nivå. Var den går mellan två
// cellcentrum är konvention, liksom terrängens yta själv.
//
// Nätet är terrängens nio nivåer med samma centrum, steg och nedtryckning
// (uniformerna delas). Ett hörn utan vatten läggs under marken. Per pixel
// räknas ytan och marken om, och pixeln kastas där djupet inte är positivt.
//
// Färgen. Vattnet ritas ogenomskinligt, och botten räknas i samma skuggare
// ur markens färg (terrängens funktion):
// - Ljuset dämpas på vägen ned till botten och upp till ögat,
//   T = exp(−κ · d · (1 + 1/cos θt)), med θt brytningsvinkeln (n = 1,33).
//   κ per färgkanal är en konvention i rent vattens ordning: rött dämpas mest
//   och blått minst. Grumlighet modelleras inte.
// - Det som sprids i vattenkroppen ger volymfärgen · (1 − T), konvention.
// - Reflexen är Fresnel med Schlicks form, F0 = ((1,33 − 1)/(1,33 + 1))² ≈ 0,020,
//   mot himlen i den speglade riktningen (atmosfar.js), och solens glitter
//   som en normerad smal topp (konvention: ytans råhet modelleras inte, och
//   toppens skärpa är vald).

import * as THREE from "three";
import { GLSL_BAS, GLSL_HOJD, GLSL_LJUS, GLSL_MARK, GLSL_NIVA, NIVAER, TORR, nivaGeometri } from "./terrang.js";

export const KAPPA = [0.45, 0.12, 0.08];       // 1/m per färgkanal, konvention
export const VOLYM = [0.010, 0.040, 0.050];    // volymfärg, konvention
const N_VATTEN = 1.33;
const F0 = ((N_VATTEN - 1) / (N_VATTEN + 1)) ** 2;

const GLSL_YTA = /* glsl */ `
uniform highp sampler2D uVatten;
// (Σ w · yta, Σ w) över de våta cellerna i en rad.
vec2 radY(int r, float x) {
  float u = x / DX - 0.5 - 0.5 * float(wrapi(r, 2));
  float fc = floor(u);
  int c = int(fc);
  float t = u - fc;
  float a = texelFetch(uVatten, ivec2(wrapi(c, uCeller.x), wrapi(r, uCeller.y)), 0).r;
  float b = texelFetch(uVatten, ivec2(wrapi(c + 1, uCeller.x), wrapi(r, uCeller.y)), 0).r;
  float wa = a > ${TORR / 2}.0 ? 1.0 - t : 0.0;
  float wb = b > ${TORR / 2}.0 ? t : 0.0;
  return vec2(wa * a + wb * b, wa + wb);
}
// Vattenytan och de våta cellernas vikt i punkten; vikt noll = inget vatten.
vec2 yta(vec2 p) {
  float v = p.y / DZ - 0.5;
  float fr = floor(v);
  int r = int(fr);
  float t = v - fr;
  vec2 s = radY(r, p.x) * (1.0 - t) + radY(r + 1, p.x) * t;
  return s.y > 1e-4 ? vec2(s.x / s.y, s.y) : vec2(0.0);
}
`;

const VERT = /* glsl */ `
${GLSL_BAS}
${GLSL_HOJD}
${GLSL_NIVA}
${GLSL_YTA}
varying vec2 vP;
varying vec3 vW;
void main() {
  vec2 p = nivaPunkt(position.xz);
  vec2 s = yta(p);
  float y = s.y > 0.0 ? s.x : hojd(p) - 2.0;
  if (iInre(p)) y -= 5000.0;
  vP = p;
  vW = vec3(p.x, y, p.y);
  gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.0);
}
`;

const FRAG = /* glsl */ `
${GLSL_BAS}
${GLSL_HOJD}
${GLSL_MARK}
${GLSL_LJUS}
${GLSL_YTA}
uniform vec3 uKappa, uVolym;
varying vec2 vP;
varying vec3 vW;
void main() {
  vec2 s = yta(vP);
  if (s.y <= 0.0) discard;
  float d = s.x - hojd(vP);
  if (d <= 0.0) discard;
  vec3 V = normalize(uKamera - vW);
  float mu = clamp(V.y, 0.0, 1.0);
  float sinT = sqrt(1.0 - mu * mu) / ${N_VATTEN.toFixed(2)};
  float cosT = sqrt(1.0 - sinT * sinT);
  vec3 T = exp(-uKappa * d * (1.0 + 1.0 / cosT));
  vec3 ljus = ljusAv(vec3(0.0, 1.0, 0.0), vW);
  vec3 under = markAlbedo(vP) * ljus * T + uVolym * ljus * (1.0 - T);
  float F = ${F0.toFixed(4)} + ${(1 - F0).toFixed(4)} * pow(1.0 - mu, 5.0);
  vec3 refl = himmelRad(reflect(-V, vec3(0.0, 1.0, 0.0)));
  vec3 H = normalize(uSol + V);
  float Fs = ${F0.toFixed(4)} + ${(1 - F0).toFixed(4)} * pow(1.0 - clamp(dot(V, H), 0.0, 1.0), 5.0);
  const float SKARPA = 800.0;
  vec3 glitter = transSol(atmPunkt(vW), uSol) * Fs * (SKARPA + 2.0) / (8.0 * PI)
               * pow(max(H.y, 0.0), SKARPA);
  vec3 col = mix(under, refl, F) + glitter;
  gl_FragColor = vec4(iLuft(col, vW), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

export class Vatten {
  constructor(scene, terrang) {
    const geo = nivaGeometri();
    this.nivaer = [];
    for (let L = 0; L < NIVAER; L++) {
      const t = terrang.nivaer[L].material.uniforms;
      // Samma uniformobjekt som terrängens nivå: centrum, steg, kamera och
      // ljus följer med när terrängen uppdaterar sina.
      const mat = new THREE.ShaderMaterial({
        vertexShader: VERT, fragmentShader: FRAG,
        uniforms: {
          ...t,
          uVatten: { value: terrang.vattenTex },
          uKappa: { value: new THREE.Vector3(...KAPPA) },
          uVolym: { value: new THREE.Vector3(...VOLYM) },
        },
      });
      // Vattnet dras en aning mot kameran: där det finns är djupet positivt
      // per pixel, men djupbufferten skiljer inte en grund yta från marken
      // långt bort. Grövre nivåer ligger bakom finare, som i terrängen.
      mat.polygonOffset = true;
      mat.polygonOffsetFactor = -1;
      mat.polygonOffsetUnits = 2 * L - 8;
      const mesh = new THREE.Mesh(geo, mat);
      mesh.frustumCulled = false;
      scene.add(mesh);
      this.nivaer.push(mesh);
    }
  }

  taBort(scene) {
    for (const m of this.nivaer) scene.remove(m);
  }
}
