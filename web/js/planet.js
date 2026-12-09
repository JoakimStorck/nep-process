// planet.js — planeten från rymden (docs/bilden.md 19, 0526).
//
// Hela klotet ur planetens karta (`planetkarta.webbpaket`, `GET /planet.bin`):
// skorpans höjd i 20 km rutor och klimatet som en region skulle få på varje plats,
// rättat årsregn och årsmedeltemperatur ur GCM:en (`klimat_planet`). Bilden räknas
// per bildpunkt. Strålen skär atmosfären och klotet, ytan belyses av solen genom
// luften, och ljuset som sprids in längs strålen räknas med samma integral och
// samma tabeller som himlen över regionen (atmosfar.js, Hillaire 2020). Mellan
// regionen och rymden är det alltså samma luft.
//
// Lagren (L):
//   natur       ytans färg ur regnet och temperaturen (konvention, se ytansFarg),
//               belyst av solen genom luften;
//   relief      höjdskikt (konvention), belyst likadant;
//   regn        rättat årsregn före orografin, jämnt belyst och utan luft;
//   temperatur  årsmedel på ytans höjd (havsnivåns med 6,5 °C/km), jämnt belyst.
// Över havet visas inga klimattal: rättelsen är anpassad på land.
//
// Styrning: dra med musen för att flytta dig över klotet, högerdra (eller
// skift-dra) för att vrida och luta blicken, hjulet för höjden och WASD för att
// glida. P lämnar vyn. Platser utöver regionen kan märkas med
// `?platser=lat,lon;lat,lon` i adressen, till exempel för en bild.

import * as THREE from "three";
import { GLSL_ATM } from "./atmosfar.js";

const RP = 6360.0;                 // km, atmosfärens klot (atmosfar.js)
const FOV = 35;                    // grader, lodrätt
const H_MIN = 100, H_MAX = 80000;  // km över havsytan
const LUTA_MAX = 1.45;             // rad från lodlinjen
const RELIEF_X = 30;               // reliefens överdrift i skuggningen, konvention
const EXPONERING = 3.5;            // konvention: ökensand i zenitsol ljus men inte vit efter tonen
const MAX_PLATSER = 8;
export const LAGER = ["natur", "relief", "regn", "temperatur"];

const VERT = /* glsl */ `
varying vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;

const FRAG = /* glsl */ `
${GLSL_ATM}
uniform highp sampler2D uHojd;     // m, (2n × n), v = (90° − lat) / 180°
uniform highp sampler2D uKlimat;   // r: årsregn mm, g: T vid havsnivå °C
uniform vec2 uTexel;               // 1/bredd, 1/höjd för höjden
uniform vec3 uKam, uFram, uUpp, uHoger;
uniform float uTanF, uAspekt;
uniform vec3 uSol;
uniform int uLager;
uniform float uExp;
uniform vec4 uPlats[${MAX_PLATSER}]; // normal, vinkelradie (rad); w = 0: ingen
uniform vec3 uPlatsFarg[${MAX_PLATSER}];
varying vec2 vUv;

vec2 latlon(vec3 n) { return vec2(asin(clamp(n.z, -1.0, 1.0)), atan(n.y, n.x)); }
vec2 uvAv(vec2 ll) {
  return vec2(fract(ll.y / (2.0 * PI)), (0.5 * PI - ll.x) / PI);
}
float hojd(vec2 uv) { return texture(uHojd, uv).r; }

// Skuggningens normal ur höjdens lutning, överdriven RELIEF_X gånger (konvention).
vec3 normalen(vec3 n, vec2 ll, vec2 uv) {
  float cl = max(cos(ll.x), 0.05);
  float he = hojd(uv + vec2(uTexel.x, 0.0)), hw = hojd(uv - vec2(uTexel.x, 0.0));
  float hn = hojd(uv - vec2(0.0, uTexel.y)), hs = hojd(uv + vec2(0.0, uTexel.y));
  float dx = 2.0 * uTexel.x * 2.0 * PI * RP * 1000.0 * cl;   // m
  float dy = 2.0 * uTexel.y * PI * RP * 1000.0;
  float se = (he - hw) / dx, sn = (hn - hs) / dy;
  vec3 E = normalize(vec3(-sin(ll.y), cos(ll.y), 0.0));
  vec3 N = cross(n, E);
  return normalize(n - ${RELIEF_X.toFixed(1)} * (se * E + sn * N));
}

vec3 blanda(float x, float a, float b, vec3 ca, vec3 cb) {
  return mix(ca, cb, smoothstep(a, b, x));
}

// Ytans reflektans (konvention, ungefärliga albedon): havet efter djupet; landet
// efter regnet som öken, stäpp, gräsmark och skog, och efter temperaturen som
// tundra och is. Det är en bild av klimatet, inte modellens flora.
vec3 ytansFarg(float z, float p, float t) {
  if (z <= 0.0) {
    vec3 c = blanda(-z, 0.0, 200.0, vec3(0.05, 0.13, 0.16), vec3(0.025, 0.07, 0.12));
    return blanda(-z, 200.0, 4000.0, c, vec3(0.012, 0.03, 0.07));
  }
  float lp = log(max(p, 1.0));
  vec3 c = vec3(0.46, 0.38, 0.26);                                       // öken
  c = blanda(lp, log(200.0), log(400.0), c, vec3(0.34, 0.31, 0.21));     // stäpp
  c = blanda(lp, log(500.0), log(900.0), c, vec3(0.17, 0.21, 0.10));     // gräs
  c = blanda(lp, log(1000.0), log(1800.0), c, vec3(0.06, 0.11, 0.05));   // skog
  c = blanda(t, 3.0, -2.0, c, vec3(0.24, 0.23, 0.19));                   // tundra
  c = blanda(t, -8.0, -14.0, c, vec3(0.80, 0.82, 0.86));                 // is
  return c;
}

vec3 reliefFarg(float z) {
  if (z <= 0.0) {
    vec3 c = blanda(-z, 0.0, 200.0, vec3(0.30, 0.52, 0.66), vec3(0.16, 0.34, 0.52));
    return blanda(-z, 200.0, 5000.0, c, vec3(0.05, 0.13, 0.30));
  }
  vec3 c = vec3(0.20, 0.36, 0.16);
  c = blanda(z, 0.0, 600.0, c, vec3(0.50, 0.50, 0.28));
  c = blanda(z, 600.0, 1800.0, c, vec3(0.50, 0.36, 0.22));
  c = blanda(z, 1800.0, 3500.0, c, vec3(0.62, 0.60, 0.58));
  return blanda(z, 3500.0, 6000.0, c, vec3(0.95, 0.95, 0.95));
}

// Regnets skala, logaritmisk 100–3 000 mm; temperaturens −20–32 °C.
vec3 regnFarg(float p) {
  float x = clamp((log(max(p, 1.0)) - log(100.0)) / (log(3000.0) - log(100.0)), 0.0, 1.0);
  vec3 c = blanda(x, 0.0, 0.3, vec3(0.60, 0.42, 0.20), vec3(0.85, 0.76, 0.50));
  c = blanda(x, 0.3, 0.6, c, vec3(0.55, 0.76, 0.45));
  c = blanda(x, 0.6, 0.8, c, vec3(0.18, 0.56, 0.56));
  return blanda(x, 0.8, 1.0, c, vec3(0.10, 0.24, 0.56));
}
vec3 tempFarg(float t) {
  vec3 c = blanda(t, -20.0, 0.0, vec3(0.16, 0.24, 0.62), vec3(0.56, 0.74, 0.90));
  c = blanda(t, 0.0, 15.0, c, vec3(0.95, 0.94, 0.84));
  c = blanda(t, 15.0, 25.0, c, vec3(0.94, 0.60, 0.30));
  return blanda(t, 25.0, 32.0, c, vec3(0.68, 0.14, 0.10));
}

vec3 platsRing(vec3 n, vec3 c) {
  for (int i = 0; i < ${MAX_PLATSER}; i++) {
    vec4 pl = uPlats[i];
    if (pl.w <= 0.0) continue;
    float a = acos(clamp(dot(n, pl.xyz), -1.0, 1.0));
    float r = a / pl.w;
    if (r > 0.72 && r < 1.0) return uPlatsFarg[i];
    if (r >= 1.0 && r < 1.18) return vec3(0.0);
  }
  return c;
}

void main() {
  vec2 q = vUv * 2.0 - 1.0;
  vec3 rd = normalize(uFram + q.x * uTanF * uAspekt * uHoger + q.y * uTanF * uUpp);
  vec3 ro = uKam;
  float tg = sfarIn(ro, rd, RP);
  vec3 L = vec3(0.0);
  bool data = uLager >= 2;
  if (data) {
    // Kartan: jämnt ljus från kameran, en tunn rand av luft, ingen natt.
    if (tg > 0.0) {
      vec3 p = ro + rd * tg, n = normalize(p);
      vec2 ll = latlon(n), uv = uvAv(ll);
      float z = hojd(uv);
      vec2 k = texture(uKlimat, uv).rg;
      vec3 c = z <= 0.0 ? vec3(0.13, 0.15, 0.18)
             : (uLager == 2 ? regnFarg(k.r) : tempFarg(k.g - 6.5e-3 * z));
      vec3 nn = normalen(n, ll, uv);
      float sk = 0.7 + 0.3 * max(0.0, dot(nn, -rd)) + 0.15 * dot(nn - n, normalize(uUpp - uHoger));
      c = platsRing(n, c * sk);
      gl_FragColor = vec4(c, 1.0);
    } else {
      float b = sfarIn(ro, rd, RP + 60.0) > 0.0 ? 0.25 : 0.0;
      gl_FragColor = vec4(vec3(0.3, 0.45, 0.7) * b, 1.0);
    }
    return;
  }
  // Ljuset: in genom atmosfärens topp, till ytan eller ut igen.
  float b = dot(ro, rd), cc = dot(ro, ro) - RA * RA, d = b * b - cc;
  if (d > 0.0) {
    float s = sqrt(d), t0 = max(-b - s, 0.0), t1 = -b + s;
    if (t1 > 0.0) {
      float tSlut = tg > 0.0 ? tg : t1;
      vec3 T;
      L = luftIntegral(ro + rd * t0, rd, tSlut - t0, 32, uSol, T);
      if (tg > 0.0) {
        vec3 p = ro + rd * tg, n = normalize(p);
        vec2 ll = latlon(n), uv = uvAv(ll);
        float z = hojd(uv);
        vec2 k = texture(uKlimat, uv).rg;
        vec3 alb = uLager == 0 ? ytansFarg(z, k.r, k.g - 6.5e-3 * z) : reliefFarg(z);
        vec3 nn = z > 0.0 ? normalen(n, ll, uv) : n;
        // Solens ljus genom luften en halv kilometer över ytan: på själva ytan
        // avgör avrundningen om klotet skuggar punkten.
        vec3 Es = transSol(n * (RP + 0.5), uSol);
        // Himlens ljus på ytan: en sjättedel av solens på ett vågrätt plan,
        // som en klar himmel ungefär ger (konvention).
        vec3 E = Es * max(0.0, dot(nn, uSol)) + 0.16 * Es * max(0.0, dot(n, uSol) + 0.1);
        vec3 Ly = alb / PI * E;
        if (z <= 0.0) {
          // Solens glitter i havet (konvention): Blinn–Phong, matt.
          vec3 h = normalize(uSol - rd);
          Ly += Es * 0.06 * pow(max(0.0, dot(n, h)), 120.0) * max(0.0, dot(n, uSol));
        }
        L += T * platsRing(n, Ly * uExp) / uExp;
      }
    }
  }
  if (tg < 0.0 && dot(rd, uSol) > 0.99998918) L += vec3(40.0);   // solskivan, mättad
  gl_FragColor = vec4(L * uExp, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

function grad(x) { return (x * 180) / Math.PI; }
function rad(x) { return (x * Math.PI) / 180; }
function normal(latR, lonR) {
  return new THREE.Vector3(Math.cos(latR) * Math.cos(lonR), Math.cos(latR) * Math.sin(lonR), Math.sin(latR));
}

export class Planet {
  constructor(canvas, atm) {
    this.canvas = canvas;
    this.atm = atm;
    this.aktiv = false;
    this.data = null;        // {huvud, hojd, regn, temp, n}
    this.fel = null;
    this.lager = 0;
    this.lat = 0; this.lon = 0;   // rad, punkten under kameran
    this.h = 8000;                // km över havsytan
    this.kurs = 0;                // rad från norr mot öster
    this.luta = 0;                // rad från lodlinjen
    this.platser = [];            // [{lat, lon, namn, farg}]
    this.pekare = null;           // [x, y] i bildpunkter
    this.ringPx = 9;              // ringarnas radie i ritytans punkter (större i en stor bild)
    this.keys = new Set();
    this.uniforms = {
      uTrans: atm.uniforms.uTrans, uMs: atm.uniforms.uMs,
      uHojd: { value: null }, uKlimat: { value: null },
      uTexel: { value: new THREE.Vector2(1, 1) },
      uKam: { value: new THREE.Vector3() }, uFram: { value: new THREE.Vector3() },
      uUpp: { value: new THREE.Vector3() }, uHoger: { value: new THREE.Vector3() },
      uTanF: { value: Math.tan(rad(FOV / 2)) }, uAspekt: { value: 1 },
      uSol: { value: new THREE.Vector3(1, 0, 0) },
      uLager: { value: 0 }, uExp: { value: EXPONERING },
      uPlats: { value: Array.from({ length: MAX_PLATSER }, () => new THREE.Vector4()) },
      uPlatsFarg: { value: Array.from({ length: MAX_PLATSER }, () => new THREE.Vector3()) },
    };
    this.mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, uniforms: this.uniforms,
      depthTest: false, depthWrite: false,
    });
    this.scen = new THREE.Scene();
    const q = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.mat);
    q.frustumCulled = false;
    this.scen.add(q);
    this.kam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this._styrning();
  }

  // Kartan hämtas första gången vyn öppnas; servern räknar den då (några sekunder).
  async ladda() {
    if (this.data || this._laddar) return this._laddar;
    this._laddar = (async () => {
      const r = await fetch("planet.bin");
      if (!r.ok) throw new Error(`planetens karta: ${r.status} ${(await r.text()).trim()}`);
      const buf = await r.arrayBuffer();
      const n = new DataView(buf).getUint32(0, true);
      const huvud = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
      const bas = 4 + n, ar = {};
      for (const a of huvud.arrayer) {
        const T = a.dtype === "<i2" ? Int16Array : Float32Array;
        const len = a.form.reduce((x, y) => x * y, 1);
        ar[a.namn] = { v: new T(buf.slice(bas + a.offset, bas + a.offset + len * T.BYTES_PER_ELEMENT)), form: a.form };
      }
      const [hr, hk] = ar.hojd_m.form, [kr, kk] = ar.regn_mm_ar.form;
      const hh = new Uint16Array(hr * hk);
      for (let i = 0; i < hh.length; i++) hh[i] = THREE.DataUtils.toHalfFloat(ar.hojd_m.v[i]);
      const th = new THREE.DataTexture(hh, hk, hr, THREE.RedFormat, THREE.HalfFloatType);
      const kl = new Uint16Array(kr * kk * 2);
      for (let i = 0; i < kr * kk; i++) {
        kl[2 * i] = THREE.DataUtils.toHalfFloat(ar.regn_mm_ar.v[i]);
        kl[2 * i + 1] = THREE.DataUtils.toHalfFloat(ar.t_hav_c.v[i]);
      }
      const tk = new THREE.DataTexture(kl, kk, kr, THREE.RGFormat, THREE.HalfFloatType);
      for (const t of [th, tk]) {
        t.wrapS = THREE.RepeatWrapping; t.wrapT = THREE.ClampToEdgeWrapping;
        t.magFilter = t.minFilter = THREE.LinearFilter;
        t.needsUpdate = true;
      }
      this.uniforms.uHojd.value = th;
      this.uniforms.uKlimat.value = tk;
      this.uniforms.uTexel.value.set(1 / hk, 1 / hr);
      this.data = { huvud, hojd: ar.hojd_m.v, hr, hk, regn: ar.regn_mm_ar.v, temp: ar.t_hav_c.v, kr, kk };
      const rg = huvud.region;
      this.platser = [{ lat: rad(rg.latitud), lon: rad(rg.longitud), namn: "regionen", farg: [1.0, 0.82, 0.29] }];
      const extra = new URLSearchParams(location.search).get("platser");
      if (extra) {
        for (const s of extra.split(";").slice(0, MAX_PLATSER - 1)) {
          const [la, lo] = s.split(",").map(Number);
          if (Number.isFinite(la) && Number.isFinite(lo)) {
            this.platser.push({ lat: rad(la), lon: rad(lo), namn: `${la}, ${lo}`, farg: [0.95, 0.95, 0.95] });
          }
        }
      }
    })();
    try { await this._laddar; } catch (e) { this.fel = String(e.message || e); this._laddar = null; throw e; }
  }

  // Öppna vyn över en punkt (grader), på höjden h km, med kurs och lutning (rad).
  oppna({ lat, lon, h = 8000, kurs = 0, luta = 0 } = {}) {
    if (lat !== undefined) this.lat = rad(lat);
    if (lon !== undefined) this.lon = rad(lon);
    this.h = Math.max(H_MIN, Math.min(H_MAX, h));
    this.kurs = kurs; this.luta = Math.max(0, Math.min(LUTA_MAX, luta));
    this.aktiv = true;
    this.ladda().catch(() => {});
  }

  stang() { this.aktiv = false; this.keys.clear(); }

  // Kamerans ram i klotets rum, km.
  _ram() {
    const U = normal(this.lat, this.lon);
    const E = new THREE.Vector3(-Math.sin(this.lon), Math.cos(this.lon), 0);
    const N = new THREE.Vector3().crossVectors(U, E);
    const H = N.clone().multiplyScalar(Math.cos(this.kurs)).addScaledVector(E, Math.sin(this.kurs));
    const fram = U.clone().multiplyScalar(-Math.cos(this.luta)).addScaledVector(H, Math.sin(this.luta));
    const upp = U.clone().multiplyScalar(Math.sin(this.luta)).addScaledVector(H, Math.cos(this.luta));
    const hoger = new THREE.Vector3().crossVectors(fram, upp).normalize();
    return { kam: U.clone().multiplyScalar(RP + this.h), fram, upp, hoger, U, E, N, H };
  }

  // Punkten på klotet under en bildpunkt, eller null.
  traff(px, py) {
    const r = this.canvas.getBoundingClientRect();
    const f = this._ram();
    const qx = (px / r.width) * 2 - 1, qy = 1 - (py / r.height) * 2;
    const t = this.uniforms.uTanF.value;
    const rd = f.fram.clone().addScaledVector(f.hoger, qx * t * (r.width / r.height))
      .addScaledVector(f.upp, qy * t).normalize();
    const b = f.kam.dot(rd), c = f.kam.lengthSq() - RP * RP, d = b * b - c;
    if (d < 0) return null;
    const tt = -b - Math.sqrt(d);
    if (tt <= 0) return null;
    const n = f.kam.clone().addScaledVector(rd, tt).normalize();
    return { lat: Math.asin(n.z), lon: Math.atan2(n.y, n.x) };
  }

  // Kartans tal i en punkt (rad): höjden (m) och, på land, klimatet.
  tal(lat, lon) {
    const D = this.data;
    if (!D) return null;
    const u = (((lon / (2 * Math.PI)) % 1) + 1) % 1, v = (Math.PI / 2 - lat) / Math.PI;
    const ih = Math.min(D.hr - 1, Math.floor(v * D.hr)), jh = Math.min(D.hk - 1, Math.floor(u * D.hk));
    const z = D.hojd[ih * D.hk + jh];
    const ik = Math.min(D.kr - 1, Math.floor(v * D.kr)), jk = Math.min(D.kk - 1, Math.floor(u * D.kk));
    const p = D.regn[ik * D.kk + jk], t = D.temp[ik * D.kk + jk];
    return { z, p, t: t - 6.5e-3 * Math.max(z, 0) };
  }

  _styrning() {
    const c = this.canvas;
    c.addEventListener("contextmenu", (e) => { if (this.aktiv) e.preventDefault(); });
    c.addEventListener("pointermove", (e) => {
      if (!this.aktiv) return;
      const r = c.getBoundingClientRect();
      this.pekare = [e.clientX - r.left, e.clientY - r.top];
      if (!e.buttons) return;
      const vrid = (e.buttons & 2) || e.shiftKey;
      if (vrid) {
        this.kurs += e.movementX * 0.005;
        this.luta = Math.max(0, Math.min(LUTA_MAX, this.luta - e.movementY * 0.005));
        return;
      }
      // Marken följer pekaren ungefär: en bildpunkt är h · (2 tan(F/2) / höjd) km.
      const km = (this.h * 2 * this.uniforms.uTanF.value) / r.height;
      const a = km / RP;
      const sk = Math.cos(this.kurs), sn = Math.sin(this.kurs);
      const fram = e.movementY * a, sida = -e.movementX * a;
      this._glid(fram * sk - sida * sn, fram * sn + sida * sk);
    });
    c.addEventListener("wheel", (e) => {
      if (!this.aktiv) return;
      this.h = Math.max(H_MIN, Math.min(H_MAX, this.h * (e.deltaY > 0 ? 1.2 : 1 / 1.2)));
      e.preventDefault();
    }, { passive: false });
    document.addEventListener("keydown", (e) => {
      if (!this.aktiv) return;
      this.keys.add(e.code);
      if (e.code === "KeyL") this.lager = (this.lager + 1) % LAGER.length;
    });
    document.addEventListener("keyup", (e) => this.keys.delete(e.code));
  }

  // Flytta punkten under kameran dn rad norrut och de rad österut.
  _glid(dn, de) {
    this.lat = Math.max(-1.55, Math.min(1.55, this.lat + dn));
    this.lon = this.lon + de / Math.max(Math.cos(this.lat), 0.05);
  }

  update(dt) {
    const k = this.keys;
    const v = (0.4 * this.h / RP) * dt;   // en dryg tredjedel av höjden per sekund
    let f = 0, s = 0;
    if (k.has("KeyW")) f += 1;
    if (k.has("KeyS")) f -= 1;
    if (k.has("KeyD")) s += 1;
    if (k.has("KeyA")) s -= 1;
    if (f || s) {
      const ck = Math.cos(this.kurs), sk = Math.sin(this.kurs);
      this._glid(v * (f * ck - s * sk), v * (f * sk + s * ck));
    }
  }

  // Solen ur bildrutans deklination (rad) och soltiden vid regionen.
  setSol(deklination, klocka) {
    const rg = this.data ? this.data.huvud.region : { longitud: 0 };
    const lonS = rad(rg.longitud) - rad(15 * (klocka - 12));
    this.uniforms.uSol.value.copy(normal(deklination, lonS));
  }

  rita(renderer) {
    if (!this.data) {
      renderer.setRenderTarget(null);
      renderer.setClearColor(0x000000, 1);
      renderer.clear();
      return;
    }
    const u = this.uniforms, f = this._ram();
    // Ritytans egna punkter, inte sidans: en bild kan ritas större än skärmen.
    const r = { width: this.canvas.width, height: this.canvas.height };
    u.uKam.value.copy(f.kam); u.uFram.value.copy(f.fram);
    u.uUpp.value.copy(f.upp); u.uHoger.value.copy(f.hoger);
    u.uAspekt.value = r.width / Math.max(1, r.height);
    u.uLager.value = this.data ? this.lager : 0;
    // Ringarna hålls omkring `ringPx` bildpunkter i radie.
    const px = (2 * u.uTanF.value) / Math.max(1, r.height);
    for (let i = 0; i < MAX_PLATSER; i++) {
      const pl = this.platser[i];
      if (!pl || !this.data) { u.uPlats.value[i].set(0, 0, 0, 0); continue; }
      const n = normal(pl.lat, pl.lon);
      const avst = n.clone().multiplyScalar(RP).distanceTo(f.kam);
      u.uPlats.value[i].set(n.x, n.y, n.z, (this.ringPx * px * avst) / RP);
      u.uPlatsFarg.value[i].set(...pl.farg);
    }
    renderer.render(this.scen, this.kam);
  }

  // HUD:ens rader.
  hudRader() {
    const ut = [];
    const lat = grad(this.lat), lon = ((grad(this.lon) % 360) + 360) % 360;
    const hkm = this.h >= 1000 ? `${(this.h / 1000).toFixed(1)} tusen km` : `${this.h.toFixed(0)} km`;
    ut.push(`planeten${this.data ? ` (frö ${this.data.huvud["frö"]})` : ""}: kameran över `
      + `${Math.abs(lat).toFixed(1)}° ${lat >= 0 ? "N" : "S"} ${lon.toFixed(1)}° Ö på ${hkm}, `
      + `kurs ${(((grad(this.kurs) % 360) + 360) % 360).toFixed(0)}°, lutning ${grad(this.luta).toFixed(0)}°  `
      + `lager ${LAGER[this.lager]}   [P: tillbaka  L: lager  dra: flytta  högerdra: vrid och luta  hjul: höjd  WASD]`);
    if (this.fel) ut.push(this.fel);
    else if (!this.data) ut.push("hämtar planetens karta (servern räknar den första gången, några sekunder)");
    if (this.data && this.pekare) {
      const t = this.traff(...this.pekare);
      if (t) {
        const v = this.tal(t.lat, t.lon), la = grad(t.lat), lo = ((grad(t.lon) % 360) + 360) % 360;
        let s = `under pekaren ${Math.abs(la).toFixed(1)}° ${la >= 0 ? "N" : "S"} ${lo.toFixed(1)}° Ö: `;
        s += v.z > 0 ? `land ${v.z.toFixed(0)} m, årsregn ${v.p.toFixed(0)} mm, årsmedel ${v.t.toFixed(1)} °C`
                     : `hav, djup ${(-v.z).toFixed(0)} m`;
        ut.push(s);
      }
    }
    if (this.lager === 2) ut.push("regn: brunt 100 mm · gult 280 · grönt 770 · blågrönt 1 500 · blått 3 000 mm och mer (log)");
    if (this.lager === 3) ut.push("temperatur: blått −20 °C · ljusblått 0 · ljust 15 · orange 25 · rött 32 °C");
    return ut;
  }

  konvention() {
    const l = LAGER[this.lager];
    const bas = `planeten från rymden: skorpans höjd i 20 km rutor (det fraktala fältet syns inte på den skalan), relief i skuggningen ${RELIEF_X}× överdriven; regionen gul ring, andra platser vita, ringarna 9 bildpunkter`;
    if (l === "natur") return `${bas}; ytans färg ur årsregnet (öken, stäpp, gräs, skog) och temperaturen (tundra, is), inte modellens flora; himlens ljus på ytan en sjättedel av solens; havets glitter; solen ur modellens deklination och klockan vid regionen; exponering fast`;
    if (l === "relief") return `${bas}; höjdskikt; solen och luften som i naturlagret`;
    return `${bas}; ${l === "regn" ? "rättat årsregn före orografin" : "årsmedeltemperatur på ytans höjd"} som en region på platsen skulle få, jämnt belyst och utan luft; över havet inga tal`;
  }
}
