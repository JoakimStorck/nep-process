// djur.js — djuren (docs/bilden.md 13, P9 B5).
//
// Kroppen är en ellipsoid med längden 0,33 · M^(1/3) m (M våt massa i kg,
// protokoll 15), bredden 0,45 och höjden 0,55 av längden, och färgen är
// stillbildens brunt. Allt det är konvention.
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
import { METER_PER_ENHET, extentM } from "./geometri.js";
import { GLSL_LJUS } from "./terrang.js";

const LANGD_PER_KG13 = 0.33;
const BREDD = 0.45, HOJD = 0.55;
// Stillbildens färg (92, 64, 40) i sRGB, som linjärt albedo.
const ALBEDO = [92, 64, 40].map((c) => ((c / 255 + 0.055) / 1.055) ** 2.4);

const VERT = /* glsl */ `
varying vec3 vW;
varying vec3 vN;
void main() {
  vec4 w = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vW = w.xyz;
  vN = normalize(transpose(inverse(mat3(modelMatrix * instanceMatrix))) * normal);
  gl_Position = projectionMatrix * viewMatrix * w;
}
`;
const FRAG = /* glsl */ `
${GLSL_LJUS}
uniform vec3 uAlbedo;
varying vec3 vW;
varying vec3 vN;
void main() {
  vec3 col = uAlbedo * ljusAv(normalize(vN), vW);
  gl_FragColor = vec4(iLuft(col, vW), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

const SPARADE = 8;   // bildrutor i bufferten

function vinkelMix(a, b, t) {
  let d = b - a;
  d -= 2 * Math.PI * Math.round(d / (2 * Math.PI));
  return a + d * t;
}

export class Djur {
  constructor(scene, atm, kamera) {
    this.scene = scene;
    this.atm = atm;
    this.kamera = kamera;
    this.rutor = [];          // {t, tick, karta: id → [x, z, heading, massa]}
    this.spelTick = null;     // uppspelningsklockan, tick
    this.takt = 0;            // uppskattade tick per sekund
    this.senast = null;       // förra uppdateringens tid, ms
    this.ground = () => 0;
    this.wM = 1; this.hM = 1;
    this.geo = new THREE.SphereGeometry(1, 16, 10);
    this.mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG,
      uniforms: { ...atm.uniforms, uKamera: { value: kamera.pos }, uAlbedo: { value: new THREE.Vector3(...ALBEDO) } },
    });
    this.mesh = null;
    this._kapacitet(256);
    this.antal = 0;
    this.spar = null;         // {id, punkter: [[t, x, z, tick]]} för prov
    this._m = new THREE.Matrix4();
    this._q = new THREE.Quaternion();
    this._s = new THREE.Vector3();
    this._p = new THREE.Vector3();
    this._upp = new THREE.Vector3(0, 1, 0);
  }

  _kapacitet(n) {
    if (this.mesh) { this.scene.remove(this.mesh); this.mesh.dispose(); }
    this.mesh = new THREE.InstancedMesh(this.geo, this.mat, n);
    this.mesh.frustumCulled = false;
    this.mesh.count = 0;
    this.scene.add(this.mesh);
  }

  setVarld(width, height, ground) {
    [this.wM, this.hM] = extentM(width, height);
    this.ground = ground;
    this.rutor = [];
    this.spelTick = null;
  }

  // En ny bildruta, med ankomsttiden.
  ruta(m, t) {
    const a = m.arrays, id = a.fauna_id, n = id ? id.length : 0;
    const karta = new Map();
    for (let i = 0; i < n; i++) {
      karta.set(Number(id[i]), [a.fauna_x[i] * METER_PER_ENHET, a.fauna_y[i] * METER_PER_ENHET,
                                a.fauna_heading[i], a.fauna_massa_kg ? a.fauna_massa_kg[i] : 1]);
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
    if (!par) { this.mesh.count = 0; return; }
    const [A, B, s] = par;
    if (B.karta.size > this.mesh.instanceMatrix.count) this._kapacitet(2 * B.karta.size);
    const k = this.kamera.pos, wM = this.wM, hM = this.hM;
    let i = 0;
    for (const [id, b] of B.karta) {
      const a = A.karta.get(id) || b;
      let dx = b[0] - a[0], dz = b[1] - a[1];
      dx -= wM * Math.round(dx / wM);
      dz -= hM * Math.round(dz / hM);
      let x = a[0] + dx * s, z = a[1] + dz * s;
      x += wM * Math.round((k.x - x) / wM);
      z += hM * Math.round((k.z - z) / hM);
      const rikt = vinkelMix(a[2], b[2], s);
      const massa = a[3] + (b[3] - a[3]) * s;
      const L = LANGD_PER_KG13 * Math.cbrt(Math.max(0.01, massa));
      const y = this.ground(x, z) + 0.5 * HOJD * L;
      this._q.setFromAxisAngle(this._upp, -rikt);
      this._s.set(0.5 * L, 0.5 * HOJD * L, 0.5 * BREDD * L);
      this._p.set(x, y, z);
      this._m.compose(this._p, this._q, this._s);
      this.mesh.setMatrixAt(i++, this._m);
      if (this.spar && id === this.spar.id) this.spar.punkter.push([nu, x, z, this.spelTick, s]);
    }
    this.mesh.count = i;
    this.mesh.instanceMatrix.needsUpdate = true;
    this.antal = i;
  }
}
