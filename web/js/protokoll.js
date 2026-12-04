// protokoll.js — trådformatet i webbläsaren (docs/bilden.md 10, protokoll 12).
//
// Spegeln av `viewframe.py`: ett meddelande är fyra byte magiskt tal, en byte
// flaggor och fyra byte längd, följt av nyttolasten. Bildrutan och den statiska
// posten är ett JSON-huvud och råa buffertar på 8-byte-gränser, så att en
// buffert kan läsas som en typad array utan kopia. Rutmeddelandet är ett
// JSON-huvud följt av block som är komprimerade var för sig.
//
// Kvantiserade fält behålls som de heltal som kom på tråden (uint8, uint16)
// tillsammans med sitt intervall: grafikkortet läser dem som normerade
// texturer, och en värld på 2048² celler ryms då i några tiotal MB.
// `dequant` ger float32 med exakt samma avrundning som `viewframe.unpack`.

export const PROTOCOL_VERSION = 25;
export const HEADER_SIZE = 9;
export const TILE = 64;
export const TILE_LEVELS = 7;

const MAGIC = { NEPV: "frame", NEPS: "static", NEPT: "tiles" };
const utf8 = new TextDecoder();

export function tileGrid(width, height) {
  return [Math.ceil(width / TILE), Math.ceil(height / TILE)];
}

export function tileExtent(width, height, tid) {
  const [ntx] = tileGrid(width, height);
  const ty = Math.floor(tid / ntx), tx = tid - ty * ntx;
  const c0 = tx * TILE, r0 = ty * TILE;
  return [c0, r0, Math.min(TILE, width - c0), Math.min(TILE, height - r0)];
}

export function levelShape(w, h, level) {
  const f = 1 << level;
  return [Math.ceil(w / f), Math.ceil(h / f)];
}

const pad8 = (n) => (8 - (n % 8)) % 8;

// zlib-formatet, som Pythons `zlib.compress`, heter "deflate" i Compression Streams.
export async function inflate(u8) {
  const ds = new DecompressionStream("deflate");
  const out = new Response(new Blob([u8]).stream().pipeThrough(ds));
  return new Uint8Array(await out.arrayBuffer());
}

// Adler-32 som `zlib.adler32`, för självtestet.
export function adler32(u8, off = 0, len = u8.length - off) {
  let a = 1, b = 0;
  const end = off + len;
  for (let i = off; i < end;) {
    const stop = Math.min(end, i + 3800);
    for (; i < stop; i++) { a += u8[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

const TYPES = {
  "|u1": Uint8Array, "|b1": Uint8Array, "|i1": Int8Array,
  "<u2": Uint16Array, "<i2": Int16Array, "<u4": Uint32Array, "<i4": Int32Array,
  "<f4": Float32Array, "<f8": Float64Array, "<i8": BigInt64Array, "<u8": BigUint64Array,
};

function typed(buf, off, dtype, count) {
  const T = TYPES[dtype];
  if (!T) throw new Error(`okänd typ på tråden: ${dtype}`);
  return new T(buf, off, count);
}

// Heltal på tråden till float32, uttryck för uttryck som `_dequantize`:
// (r / top) · (hi − lo) + lo, varje steg avrundat till float32.
export function dequant(raw, q) {
  if (!q) return raw;
  const top = Math.fround(raw instanceof Uint16Array ? 65535 : 255);
  const span = Math.fround(q[1] - q[0]), lo = Math.fround(q[0]);
  const out = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i++) {
    out[i] = Math.fround(Math.fround(Math.fround(raw[i] / top) * span) + lo);
  }
  return out;
}

export function messageKind(u8) {
  const m = String.fromCharCode(u8[0], u8[1], u8[2], u8[3]);
  const k = MAGIC[m];
  if (!k) throw new Error(`okänt magiskt tal på tråden: ${m}`);
  return k;
}

async function payloadOf(ab) {
  const head = new DataView(ab, 0, HEADER_SIZE);
  const flags = head.getUint8(4), n = head.getUint32(5, true);
  const raw = new Uint8Array(ab, HEADER_SIZE, n);
  // Kopian ger en buffert som börjar på noll, så att 8-byte-gränserna håller.
  return flags & 1 ? await inflate(raw) : raw.slice();
}

function jsonHeader(p) {
  const hlen = new DataView(p.buffer, p.byteOffset, 4).getUint32(0, true);
  return [JSON.parse(utf8.decode(p.subarray(4, 4 + hlen))), 4 + hlen];
}

// Bildrutan eller den statiska posten: skalärerna och arrayerna (heltal på
// tråden, med intervall i `q`). `bad` listar arrayer vars Adler-32 inte stämde.
async function decodeRecord(ab) {
  const p = await payloadOf(ab);
  const [h] = jsonHeader(p);
  if (h.protocol !== PROTOCOL_VERSION) {
    throw new Error(`protokoll ${h.protocol} från servern, sidan talar ${PROTOCOL_VERSION}`);
  }
  const arrays = {}, q = {}, bad = [];
  let checked = 0;
  for (const s of h.arrays) {
    const count = s.s.reduce((a, b) => a * b, 1);
    const a = typed(p.buffer, s.o, s.d, s.s.length ? count : 0);
    if ("k" in s) {
      checked++;
      if (adler32(p, s.o, a.byteLength) !== s.k) bad.push(s.n);
    }
    arrays[s.n] = a;
    q[s.n] = s.q;
    if (s.s.length > 1) a.shape = s.s;
  }
  return { scalars: h.scalars, arrays, q, bad, checked };
}

// Rutmeddelandet: varje block uppackat till sina fält, på blockets nivå.
async function decodeTiles(ab) {
  const p = await payloadOf(ab);
  const [h, start] = jsonHeader(p);
  if (h.protocol !== PROTOCOL_VERSION) {
    throw new Error(`rutor med protokoll ${h.protocol}, sidan talar ${PROTOCOL_VERSION}`);
  }
  const blocks = [], bad = [];
  let off = start, checked = 0;
  for (const blk of h.blocks) {
    const [g, tid, L, v, clen] = blk;
    const raw = await inflate(p.subarray(off, off + clen));
    off += clen;
    if (blk.length > 5) {
      checked++;
      if (adler32(raw) !== blk[5]) bad.push(`${g}:${tid}:${L}`);
    }
    const [c0, r0, w, hh] = tileExtent(h.w, h.h, tid);
    if (g === "plantor") {
      // Mellanbandets plantor (protokoll 17): antalet, sedan fälten, vart och
      // ett utfyllt till åtta byte; platsen från rutans första kolumn och rad.
      const n = new DataView(raw.buffer, raw.byteOffset, 4).getUint32(0, true);
      const fields = {};
      let o = 8;
      for (const [name, dtype, qr] of h.fields[g]) {
        const a = typed(raw.buffer, o, dtype, n);
        o += a.byteLength;
        o += pad8(o);
        fields[name] = { raw: a, q: qr };
      }
      blocks.push({ g, tid, L, v, c0, r0, n, fields });
      continue;
    }
    const [wl, hl] = levelShape(w, hh, L);
    const fields = {};
    let o = 0;
    for (const [name, dtype, qr] of h.fields[g]) {
      const a = typed(raw.buffer, o, dtype, wl * hl);
      o += a.byteLength;
      o += pad8(o);
      fields[name] = { raw: a, q: qr };
    }
    blocks.push({ g, tid, L, v, c0, r0, w, h: hh, wl, hl, fields });
  }
  return { tick: h.tick, width: h.w, height: h.h, blocks, bad, checked };
}

export async function decodeMessage(ab) {
  const kind = messageKind(new Uint8Array(ab, 0, 4));
  if (kind === "tiles") return { kind, ...(await decodeTiles(ab)) };
  return { kind, ...(await decodeRecord(ab)) };
}
