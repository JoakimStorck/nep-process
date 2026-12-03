// prov.js — prov av bilden i sidan, för `webbprov.py` (docs/bilden.md 18).
//
// koschmieder(): kontrasten hos svarta tavlor på 1 och 2 km mot himlen vid
// horisonten bakom dem, mot Koschmieders C = exp(−σ d) med σ = 3,912/V
// (avsnitt 9.3). Tavlorna ritas med samma luftperspektiv som marken. Allt
// utom himlen döljs under provet: terrängen och vattnet, eftersom horisonten
// i en torusvärld alltid är land, och plantorna och djuren, som annars står
// mellan kameran och tavlorna (sedan mellanbandet, 0320). Världens gräns
// (uVarldR, 0322) gäller inte tavlorna. Bilden läses linjärt, utan
// tonmappning, i den gröna kanalen
// (550 nm, sikten definieras där) och i luminansen.

import * as THREE from "three";
import { SIGMA_550 } from "./atmosfar.js";
import { GLSL_LJUS } from "./terrang.js";

const VERT = /* glsl */ `
varying vec3 vW;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vW = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}
`;
const FRAG = /* glsl */ `
${GLSL_LJUS}
varying vec3 vW;
void main() {
  gl_FragColor = vec4(iLuft(vec3(0.0), vW), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

export function koschmieder(state, avstand = [1000, 2000]) {
  const { renderer, scene, kamera, atm } = state;
  const gl = renderer.getContext();
  const dolda = [];
  for (const o of scene.children) {
    if (o !== atm.himmel && o.visible) { o.visible = false; dolda.push(o); }
  }
  const tm = renderer.toneMapping, cs = renderer.outputColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;

  // Blicken vågrät, vinkelrätt mot solens riktning i planet.
  const s = atm.uniforms.uSol.value;
  const fram = new THREE.Vector2(-s.z, s.x);
  if (fram.lengthSq() < 1e-8) fram.set(0, -1);
  fram.normalize();
  const k0 = kamera.state;
  const y = 2.0;
  kamera.set({ x: k0.x, z: k0.z, y, yaw: Math.atan2(-fram.x, -fram.y), pitch: 0, fly: true });
  kamera.update(0);
  atm.update(kamera.pos);
  kamera.cam.updateMatrixWorld();

  const mat = new THREE.ShaderMaterial({
    vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide,
    // Provet gäller luften, så världens gräns (terrang.js, iLuft) stängs av.
    uniforms: { ...atm.uniforms, uKamera: { value: kamera.pos.clone() }, uVarldR: { value: 0 },
                uKant: { value: new THREE.Vector4(0, 0, 0, 0) } },
  });
  const tavlor = avstand.map((d, i) => {
    // Sida vid sida, fyra grader isär, samma vinkelstorlek på alla avstånd.
    const vinkel = (i - (avstand.length - 1) / 2) * 0.07;
    const dir = new THREE.Vector2(fram.x * Math.cos(vinkel) - fram.y * Math.sin(vinkel),
                                  fram.x * Math.sin(vinkel) + fram.y * Math.cos(vinkel));
    const m = new THREE.Mesh(new THREE.PlaneGeometry(0.03 * d, 0.012 * d), mat);
    m.position.set(kamera.pos.x + dir.x * d, y, kamera.pos.z + dir.y * d);
    m.lookAt(kamera.pos);
    m.frustumCulled = false;
    scene.add(m);
    return m;
  });

  const W = gl.drawingBufferWidth, H = gl.drawingBufferHeight;
  const px = tavlor.map((m) => {
    const p = m.position.clone().project(kamera.cam);
    return [Math.round((p.x + 1) / 2 * W), Math.round((p.y + 1) / 2 * H)];
  });
  const las = () => {
    renderer.render(scene, kamera.cam);
    return px.map(([x, yy]) => {
      const a = new Uint8Array(4);
      gl.readPixels(x, yy, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, a);
      return [a[0], a[1], a[2]];
    });
  };
  const med = las();
  for (const m of tavlor) m.visible = false;
  const utan = las();

  for (const m of tavlor) { scene.remove(m); m.geometry.dispose(); }
  mat.dispose();
  for (const o of dolda) o.visible = true;
  renderer.toneMapping = tm;
  renderer.outputColorSpace = cs;
  kamera.set(k0);

  const lum = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  return avstand.map((d, i) => {
    const vantat = Math.exp(-SIGMA_550 * d / 1000);
    const Cg = 1 - med[i][1] / utan[i][1];
    const Cl = 1 - lum(med[i]) / lum(utan[i]);
    return {
      d, tavla: med[i], himmel: utan[i], vantat: +vantat.toFixed(4),
      C_gron: +Cg.toFixed(4), C_lum: +Cl.toFixed(4),
      avvikelse_gron: +((Cg - vantat) / vantat).toFixed(4),
      under_taket: Math.max(...utan[i]) < 255,   // himlen inte mättad i 8 bitar
    };
  });
}
